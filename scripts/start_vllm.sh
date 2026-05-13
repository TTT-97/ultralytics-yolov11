#!/bin/bash
# 启动 Qwen3.5-9B vLLM 推理服务
# 使用 GPU 0 (L20 46GB)，不影响 GPU 1 上的训练任务

set -e

MODEL_PATH="/ai/tlf_work/models/Qwen/Qwen3.5-9B"
VENV_DIR="/ai/tlf_work/venvs/vllm"
PORT=8000

source ${VENV_DIR}/bin/activate

if [ ! -d "${MODEL_PATH}" ]; then
    echo "ERROR: 模型路径不存在: ${MODEL_PATH}"
    echo "请先运行: bash setup_vllm.sh"
    exit 1
fi

echo "启动 Qwen3.5-9B on GPU 0, port ${PORT} ..."

CUDA_VISIBLE_DEVICES=0 vllm serve "${MODEL_PATH}" \
  --host 0.0.0.0 \
  --port ${PORT} \
  --gpu-memory-utilization 0.90 \
  --max-model-len 32768 \
  --served-model-name qwen3.5-9b \
  --reasoning-parser qwen3 \
  --trust-remote-code
