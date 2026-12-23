// sse_stub: a fast stand-in for the gateway's streaming endpoint, used only to measure the load
// client's own CPU cost (bench/run.py) at request rates the real or fake cluster cannot reach on one
// Mac. It reads the request body, then streams -tokens chunks (or max_tokens if -tokens is 0), one
// every -token-ms, in the gateway's chunk format, a final chunk with usage and x_cluster, and
// [DONE]. Not part of the serving system. Usage: go run bench/sse_stub/main.go -listen 127.0.0.1:8082
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"sync/atomic"
	"time"
)

func main() {
	listen := flag.String("listen", "127.0.0.1:8082", "address")
	tokens := flag.Int("tokens", 0, "chunks per response; 0 = request max_tokens")
	tokenMS := flag.Float64("token-ms", 3, "delay between chunks")
	flag.Parse()
	var n atomic.Int64
	http.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		var req struct {
			MaxTokens int               `json:"max_tokens"`
			Messages  []json.RawMessage `json:"messages"`
		}
		if err != nil || json.Unmarshal(body, &req) != nil {
			http.Error(w, "bad request", 400)
			return
		}
		k := *tokens
		if k == 0 {
			k = req.MaxTokens
		}
		id := fmt.Sprintf("chatcmpl-stub-%d", n.Add(1))
		w.Header().Set("Content-Type", "text/event-stream")
		f := w.(http.Flusher)
		for i := 0; i < k; i++ {
			time.Sleep(time.Duration(*tokenMS * float64(time.Millisecond)))
			fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":\"%c\"},\"finish_reason\":null,\"index\":0}],\"id\":\"%s\",\"model\":\"cluster-model\",\"object\":\"chat.completion.chunk\"}\n\n", 'A'+i%26, id)
			f.Flush()
		}
		fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":\"\"},\"finish_reason\":\"length\",\"index\":0}],\"id\":\"%s\",\"model\":\"cluster-model\",\"object\":\"chat.completion.chunk\",\"usage\":{\"completion_tokens\":%d,\"prompt_tokens\":%d,\"total_tokens\":%d},\"x_cluster\":{\"queue_ms\":1.0,\"reused_tokens\":%d}}\n\ndata: [DONE]\n\n", id, k, len(body), len(body)+k, len(body)-200)
		f.Flush()
	})
	log.Fatal(http.ListenAndServe(*listen, nil))
}
