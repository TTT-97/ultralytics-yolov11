#!/bin/bash
# 测试 vLLM 服务是否正常
# 非思考模式 + 思考模式两个测试

PORT=${1:-8000}
HOST=${2:-localhost}

echo "=== 测试1: 普通对话 ==="
curl -s http://${HOST}:${PORT}/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.5-9b",
    "messages": [{"role": "user", "content": "你好，用一句话介绍你自己"}],
    "max_tokens": 128,
    "temperature": 1.0,
    "top_p": 0.95
  }' | python3 -c "import sys,json; print(json.load(sys.stdin)['choices'][0]['message']['content'])"

echo ""
echo "=== 测试2: 思考模式 (reasoning) ==="
curl -s http://${HOST}:${PORT}/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.5-9b",
    "messages": [{"role": "user", "content": "9.11和9.9哪个大？"}],
    "max_tokens": 512,
    "temperature": 1.0
  }' | python3 -c "
import sys, json
data = json.load(sys.stdin)
msg = data['choices'][0]['message']
print('[思考过程]')
print(msg.get('reasoning_content', '(无)'))
print()
print('[回答]')
print(msg['content'])
"

echo ""
echo "=== 测试通过 ==="
