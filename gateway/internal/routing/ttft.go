package routing

import (
	"math"
	"time"
)

// P2 "ttft-aware" policy: predicted TTFT per worker =
//   queue (worker-reported queue_ms + reserved uncached tokens × prefill rate)
//   + uncached prefill (bucketed EWMA ms/token, prior until MinSamples)
//   + decode interference (EWMA ms per active sequence) + margin (k × EWMA |error|).
// Reservations are keyed by choice ID, carry the worker generation, and are
// released exactly once (first token, failure or cancel). Generation changes
// reset estimates and drop that worker's reservations. Failed or cancelled
// requests never update rates (censored observations).

var buckets = [...]int{64, 256, 1024}

func bucket(n int) int {
	for i, b := range buckets {
		if n <= b {
			return i
		}
	}
	return len(buckets)
}

const (
	Alpha        = 0.2
	MinSamples   = 8
	PriorMSPerTk = 0.5 // ms/token prefill prior; replaced per bucket after MinSamples
	PriorDecode  = 2.0 // ms of TTFT added per already-active sequence
	MarginK      = 1.0
	MaxMarginMS  = 250.0
	ReserveTTL   = 2 * time.Minute
)

type estimate struct {
	rate    [len(buckets) + 1]float64
	samples [len(buckets) + 1]int
	decode  float64
	absErr  float64
	errN    int
	base    float64 // fixed per-request overhead (intercept), learned
	baseN   int
}

func newEstimate() *estimate {
	e := &estimate{decode: PriorDecode}
	for i := range e.rate {
		e.rate[i] = PriorMSPerTk
	}
	return e
}

func (e *estimate) prefillRate(n int) float64 {
	b := bucket(n)
	if e.samples[b] < MinSamples {
		return PriorMSPerTk
	}
	return e.rate[b]
}

func clamp(v, lo, hi float64) float64 { return math.Max(lo, math.Min(hi, v)) }

type reservation struct {
	url, generation string
	tokens          int
	at              time.Time
}

// Prediction explains a ttft-aware decision without prompt content.
type Prediction struct {
	QueueMS, BaseMS, PrefillMS, InterferenceMS, MarginMS, PointMS, TotalMS float64
	Uncached                                                               int
	Fallback                                                               bool
}

func (r *Router) ttftState() {
	if r.est == nil {
		r.est = map[string]*estimate{}
		r.res = map[uint64]reservation{}
	}
}

func (r *Router) reservedTokens(url string) int {
	n := 0
	for _, v := range r.res {
		if v.url == url {
			n += v.tokens
		}
	}
	return n
}

func (r *Router) expireReservations(now time.Time) {
	for id, v := range r.res {
		if now.Sub(v.at) > ReserveTTL {
			delete(r.res, id)
			r.ReservationLeaks++
		}
	}
}

// predict must be called with r.mu held.
func (r *Router) predict(w Worker, uncached int) Prediction {
	e := r.est[w.URL]
	if e == nil {
		e = newEstimate()
		r.est[w.URL] = e
	}
	rate := e.prefillRate(uncached)
	p := Prediction{Uncached: uncached}
	p.QueueMS = w.Status.QueueMS + float64(r.reservedTokens(w.URL))*rate
	p.PrefillMS = float64(uncached) * rate
	p.InterferenceMS = float64(w.Status.Active) * e.decode
	p.BaseMS = e.base
	p.PointMS = p.QueueMS + p.BaseMS + p.PrefillMS + p.InterferenceMS
	if e.errN >= MinSamples {
		p.MarginMS = math.Min(MaxMarginMS, MarginK*e.absErr)
	}
	p.TotalMS = p.PointMS + p.MarginMS // margin: routing risk penalty only
	if w.Status.Available < uncached {
		p.TotalMS += MaxMarginMS // KV pressure: likely eviction or wait
	}
	return p
}

// resetWorker drops estimates and reservations after a generation change.
func (r *Router) resetWorker(url string) {
	if r.est == nil {
		return
	}
	delete(r.est, url)
	for id, v := range r.res {
		if v.url == url {
			delete(r.res, id)
		}
	}
}

// FirstToken releases the prefill reservation for c (idempotent).
func (r *Router) FirstToken(c Choice) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.res != nil {
		delete(r.res, c.ID)
	}
}

// Finish releases in-flight load and any remaining reservation (idempotent for
// the reservation). Use on every exit path instead of Release.
func (r *Router) Finish(c Choice) {
	r.FirstToken(c)
	r.Release(c.URL)
}

// Observe updates estimates from a successful request. ttftMS is measured at the
// gateway from dispatch to first token; queueMS is the worker-reported queue time.
func (r *Router) Observe(c Choice, ttftMS, queueMS float64) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.est == nil || c.ID == 0 {
		return
	}
	var w *Worker
	for i := range r.workers {
		if r.workers[i].URL == c.URL {
			w = &r.workers[i]
		}
	}
	if w == nil || w.Status.Generation != c.Generation {
		return // stale generation: discard
	}
	e := r.est[c.URL]
	if e == nil {
		e = newEstimate()
		r.est[c.URL] = e
	}
	if c.PredictedMS > 0 {
		err := math.Abs(c.PredictedMS - ttftMS)
		if e.errN == 0 {
			e.absErr = err
		} else {
			e.absErr += Alpha * (err - e.absErr)
		}
		e.errN++
	}
	resid := ttftMS - queueMS - float64(c.ActiveAtChoice)*e.decode - float64(c.Uncached)*e.prefillRate(c.Uncached)
	if e.baseN == 0 {
		e.base = math.Max(0, resid)
	} else {
		e.base = math.Max(0, e.base+Alpha*(resid-e.base))
	}
	e.baseN++
	exec := math.Max(0, ttftMS-queueMS-float64(c.ActiveAtChoice)*e.decode-e.base)
	if c.Uncached >= 1 {
		b := bucket(c.Uncached)
		sample := clamp(exec/float64(c.Uncached), PriorMSPerTk/4, PriorMSPerTk*4)
		if e.samples[b] == 0 {
			e.rate[b] = sample
		} else {
			e.rate[b] += Alpha * (sample - e.rate[b])
		}
		e.samples[b]++
	}
}

// chooseTTFT selects the lowest predicted TTFT; r.mu held. Returns index and prediction.
func (r *Router) chooseTTFT(eligible []int, tokens []int32, hits map[int]int, fresh map[int]bool) (int, Prediction) {
	r.ttftState()
	r.expireReservations(time.Now())
	best, sel := math.Inf(1), -1
	var bestP Prediction
	anyStale := false
	for _, i := range eligible {
		if !fresh[i] {
			anyStale = true
		}
	}
	for _, i := range eligible {
		w := r.workers[i]
		if anyStale { // conservative fallback: least loaded
			load := float64(w.Status.Active + w.Status.Queued + w.Inflight)
			if load < best {
				best, sel, bestP = load, i, Prediction{Fallback: true, Uncached: len(tokens)}
			}
			continue
		}
		p := r.predict(w, len(tokens)-hits[i])
		if p.TotalMS < best {
			best, sel, bestP = p.TotalMS, i, p
		}
	}
	if bestP.Fallback {
		r.Fallbacks++
	}
	return sel, bestP
}

// Reservations returns the number of outstanding ttft-aware reservations.
func (r *Router) Reservations() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return len(r.res)
}
