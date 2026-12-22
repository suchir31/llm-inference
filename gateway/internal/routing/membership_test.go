package routing

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestParseWorkers(t *testing.T) {
	got, err := ParseWorkers("# c\nhttp://a:1\n\nhttp://b:2\nhttp://a:1\n")
	if err != nil || len(got) != 2 {
		t.Fatalf("%v %v", got, err)
	}
	for _, bad := range []string{"", "#only", "ftp://x", "http://"} {
		if _, err := ParseWorkers(bad); err == nil {
			t.Fatalf("accepted %q", bad)
		}
	}
}

func TestSetWorkersKeepsStateAndDropsRemoved(t *testing.T) {
	r := setup(t, "ttft-aware")
	c, _ := r.Choose(toks(100), "m/t", map[string]bool{"b": true, "c": true}) // reservation on a
	added, removed := r.SetWorkers([]string{"b", "c", "d"})
	if added != 1 || removed != 1 {
		t.Fatalf("added %d removed %d", added, removed)
	}
	if len(r.res) != 0 {
		t.Fatal("removed worker's reservation not dropped")
	}
	r.Finish(c) // finishing on a removed worker is a no-op, not a panic
	// d is unprobed: ineligible until a fresh status arrives.
	for i := 0; i < 6; i++ {
		c, err := r.Choose(toks(10), "m/t", nil)
		if err != nil || c.URL == "d" || c.URL == "a" {
			t.Fatalf("chose %q err %v", c.URL, err)
		}
		r.Finish(c)
	}
	r.Update("d", Status{Generation: "g", Fingerprint: "m", Ready: true, Available: 4096}, nil)
	if !r.Ready() {
		t.Fatal("not ready")
	}
}

func TestReAddedWorkerIsFencedUntilProbed(t *testing.T) {
	r := setup(t, "least-loaded")
	r.SetWorkers([]string{"b", "c"})
	r.SetWorkers([]string{"a", "b", "c"})
	for i := 0; i < 6; i++ {
		c, _ := r.Choose(toks(10), "m/t", nil)
		if c.URL == "a" {
			t.Fatal("re-added worker used before probe")
		}
		r.Finish(c)
	}
}

func TestWatchAppliesFileAndKeepsLastGoodSet(t *testing.T) {
	r := setup(t, "least-loaded")
	path := filepath.Join(t.TempDir(), "workers")
	os.WriteFile(path, []byte("a\n"), 0o644) // invalid: keep current set
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	errs := make(chan error, 8)
	go r.Watch(ctx, File{Path: path}, 10*time.Millisecond, func(e error) {
		select {
		case errs <- e:
		default:
		}
	})
	select {
	case <-errs:
	case <-time.After(time.Second):
		t.Fatal("invalid file not reported")
	}
	if len(r.Snapshot()) != 3 {
		t.Fatal("invalid membership changed the set")
	}
	os.WriteFile(path, []byte("http://x:1,http://y:2"), 0o644)
	deadline := time.Now().Add(time.Second)
	for len(r.Snapshot()) != 2 || r.Snapshot()[0].URL != "http://x:1" {
		if time.Now().After(deadline) {
			t.Fatalf("file membership not applied: %+v", r.Snapshot())
		}
		time.Sleep(5 * time.Millisecond)
	}
}
