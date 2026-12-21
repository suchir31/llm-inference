#!/usr/bin/env bash
set -euo pipefail
curl --fail --silent http://127.0.0.1:8080/readyz
curl --fail --silent http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"cluster-model","messages":[{"role":"user","content":"Say hello."}],"max_tokens":16}' | python3 -c 'import json,sys; r=json.load(sys.stdin); assert r["choices"][0]["finish_reason"] in ("stop","length"); assert r["usage"]["prompt_tokens"]>0; print(json.dumps(r,ensure_ascii=False,indent=2))'
