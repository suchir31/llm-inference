package routing

import (
	"context"
	"errors"
	"net/url"
	"os"
	"strings"
	"time"
)

// P4 pluggable membership. Membership changes never retry or cancel requests:
// in-flight streams on a removed worker finish (or fail) normally, retry remains
// pre-output only, and a removed worker's reservations and estimates are dropped.
// A re-added URL starts with no status (ineligible until a fresh probe) and its
// generation is re-learned, so stale results are fenced by the existing
// X-Worker-Generation check and Observe's generation match.

type Membership interface {
	List() ([]string, error)
}

type Static []string

func (s Static) List() ([]string, error) { return append([]string(nil), s...), nil }

// File reads newline- or comma-separated worker URLs; lines starting with # are ignored.
type File struct{ Path string }

func (f File) List() ([]string, error) {
	b, err := os.ReadFile(f.Path)
	if err != nil {
		return nil, err
	}
	return ParseWorkers(strings.NewReplacer(",", "\n").Replace(string(b)))
}

func ParseWorkers(text string) ([]string, error) {
	seen, out := map[string]bool{}, []string{}
	for _, line := range strings.Split(text, "\n") {
		v := strings.TrimSpace(line)
		if v == "" || strings.HasPrefix(v, "#") {
			continue
		}
		u, e := url.Parse(v)
		if e != nil || u.Scheme != "http" || u.Host == "" {
			return nil, errors.New("invalid worker URL")
		}
		if !seen[v] {
			seen[v] = true
			out = append(out, v)
		}
	}
	if len(out) == 0 {
		return nil, errors.New("empty membership")
	}
	return out, nil
}

// SetWorkers applies a membership list: keeps existing workers' state, adds new
// ones unprobed, removes missing ones. Returns (added, removed).
func (r *Router) SetWorkers(urls []string) (int, int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	want := map[string]bool{}
	for _, u := range urls {
		want[u] = true
	}
	kept, have, removed := []Worker{}, map[string]bool{}, 0
	for _, w := range r.workers {
		if want[w.URL] {
			kept = append(kept, w)
			have[w.URL] = true
		} else {
			removed++
			r.resetWorker(w.URL)
		}
	}
	added := 0
	for _, u := range urls {
		if !have[u] {
			kept = append(kept, Worker{URL: u})
			added++
		}
	}
	r.workers = kept
	return added, removed
}

// Watch polls m and applies changes; invalid or unreadable lists keep the last good set.
func (r *Router) Watch(ctx context.Context, m Membership, every time.Duration, onErr func(error)) {
	t := time.NewTicker(every)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			urls, err := m.List()
			if err != nil {
				if onErr != nil {
					onErr(err)
				}
				continue
			}
			r.SetWorkers(urls)
		}
	}
}
