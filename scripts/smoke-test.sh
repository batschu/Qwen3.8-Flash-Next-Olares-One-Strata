#!/usr/bin/env bash
set -euo pipefail

HOST="${1:-http://127.0.0.1:8080}"
KEY="$(tr -d '\r\n' < /etc/llama/api-key)"

echo "== 1. Health check =="
curl -sf "$HOST/health" | jq .

echo "== 2. Models list =="
curl -sf -H "Authorization: Bearer $KEY" "$HOST/v1/models" | jq '.data[].id'

echo "== 3. Quick decode test =="
curl -sf -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  "$HOST/v1/chat/completions" \
  -d '{
    "model": "qwen3.8-flash-next",
    "temperature": 0.0,
    "max_tokens": 128,
    "messages": [{"role": "user", "content": "Write a 5-line Python function to compute Fibonacci numbers iteratively."}]
  }' | jq '{model, usage, content: .choices[0].message.content}'
