# Qwen3.5-9B 模型部署与使用指南

## 部署概况

| 项 | 详情 |
|---|---|
| 模型 | Qwen3.5-9B (阿里通义千问) |
| 参数量 | 9B |
| 部署方案 | vLLM 0.19.0 |
| 推理精度 | FP16 |
| GPU | NVIDIA L20 46GB × 1 (GPU 0) |
| 服务地址 | `http://192.168.4.80:8000/v1/` |
| API 协议 | OpenAI 兼容 |
| 上下文长度 | 16384 tokens |
| 思考模式 | 支持 (默认开启) |
| Python 环境 | `/ai/tlf_work/venvs/vllm` |

## Python 调用示例

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://192.168.4.80:8000/v1/",
    api_key="EMPTY"  # vLLM 不需要真实 key
)

# 普通对话
response = client.chat.completions.create(
    model="qwen3.5-9b",
    messages=[
        {"role": "user", "content": "帮我写一段 Python 代码，读取 YOLO 标注文件并统计每个类别的数量"}
    ],
    max_tokens=2048,
    temperature=1.0,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}}
)
print(response.choices[0].message.content)
```

## curl 测试

```bash
# 普通模式
curl http://192.168.4.80:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3.5-9b","messages":[{"role":"user","content":"你好"}],"max_tokens":256,"extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}'
```

## 结合本项目能做什么

### 1. 数据集分析与标注辅助
- 分析 YOLO 标注文件 (`labels/*.txt`)，统计各类别分布、目标尺寸分布
- 检查标注质量：发现明显错误的标注（如 bbox 超出图像边界）
- 根据类别名称自动生成数据增强策略建议

### 2. 训练脚本优化
- 根据训练日志 (mAP、loss 曲线) 分析过拟合/欠拟合问题
- 针对 rare class 检测率低的问题，给出超参数调优建议
- 帮助理解 Ultralytics/YOLO 训练参数的含义和调参方向

### 3. 模型效果分析
- 解读 `detect_compare.py` 输出的对比结果
- 分析两个模型在哪些类别上差异最大，可能的原因
- 根据检测结果给出改进数据集的建议

### 4. 代码生成与 Debug
- 生成数据增强脚本（如 `augment_data.py` 中的合成背景生成逻辑）
- 排查训练/推理过程中的报错
- 编写后处理逻辑（如 IoU 跟踪、时序平滑）

### 5. 通用问答
- YOLO/目标检测相关技术问题
- Python/CV2/PyTorch 编程问题
- Linux 服务器运维命令

## 启动与停止

```bash
# 启动 (GPU 0)
source /ai/tlf_work/venvs/vllm/bin/activate
CUDA_VISIBLE_DEVICES=0 vllm serve /ai/tlf_work/models/Qwen/Qwen3.5-9B \
  --host 0.0.0.0 --port 8000 \
  --gpu-memory-utilization 0.85 \
  --max-model-len 16384 \
  --reasoning-parser qwen3 \
  --trust-remote-code \
  --served-model-name qwen3.5-9b &

# 停止
pkill -f "vllm serve"
```

## 注意事项
- 默认开启思考模式 (`reasoning`)，回答前会先推理，适合复杂问题
- 简单问答建议关闭思考：`extra_body={"chat_template_kwargs": {"enable_thinking": false}}`
- 显存占用约 20-25GB，GPU 0 剩余约 20GB 可用于其他任务
- 当前上下文长度限制 16384 tokens（约 1-2 万字）
