#!/usr/bin/env python3
"""简单的 Qwen3.5-9B 对话客户端

用法:
    python chat.py                  # 默认连 localhost:8000
    python chat.py localhost:8888   # 自定义地址
"""

import sys
from openai import OpenAI

addr = sys.argv[1] if len(sys.argv) > 1 else "localhost:8000"
SERVER = f"http://{addr}/v1"
print(f"连接: {SERVER}\n")
client = OpenAI(base_url=SERVER, api_key="EMPTY")

print("Qwen3.5-9B 对话 (输入 quit 退出, thinking 切换思考模式)\n")

thinking = False

while True:
    try:
        q = input(">>> ").strip()
    except (EOFError, KeyboardInterrupt):
        break

    if not q:
        continue
    if q.lower() == "quit":
        break
    if q.lower() == "thinking":
        thinking = not thinking
        print(f"思考模式: {'开启' if thinking else '关闭'}\n")
        continue

    extra = {} if thinking else {"chat_template_kwargs": {"enable_thinking": False}}
    resp = client.chat.completions.create(
        model="qwen3.5-9b",
        messages=[{"role": "user", "content": q}],
        max_tokens=1024,
        temperature=1.0,
        extra_body=extra,
        stream=True,
    )

    for chunk in resp:
        delta = chunk.choices[0].delta
        if delta.content:
            print(delta.content, end="", flush=True)
    print("\n")
