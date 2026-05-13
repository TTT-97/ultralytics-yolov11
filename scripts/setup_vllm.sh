#!/bin/bash
# Qwen3.5-9B vLLM 环境安装 & 模型下载
set -e

MODEL_DIR="/ai/tlf_work/models"
VENV_DIR="/ai/tlf_work/venvs/vllm"

echo "=== 1. 创建 Python venv ==="
python3 -m venv ${VENV_DIR}
source ${VENV_DIR}/bin/activate

echo "=== 2. 升级 pip ==="
pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple

echo "=== 3. 安装 vLLM + ModelScope ==="
pip install vllm modelscope -i https://pypi.tuna.tsinghua.edu.cn/simple

echo "=== 4. 下载模型 (ModelScope) ==="
mkdir -p ${MODEL_DIR}
python -c "
from modelscope import snapshot_download
model_dir = snapshot_download('Qwen/Qwen3.5-9B', cache_dir='${MODEL_DIR}')
print(f'模型路径: {model_dir}')
"

echo ""
echo "=== 完成 ==="
echo "模型路径: ${MODEL_DIR}/Qwen/Qwen3.5-9B"
echo "启动命令: bash start_vllm.sh"
