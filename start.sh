#!/bin/bash
set -e

echo "🎙️ SoulX-Podcast 启动脚本"
echo "=========================="

# 检查nvidia-docker
if ! command -v nvidia-smi &> /dev/null; then
    echo "❌ 未检测到NVIDIA驱动"
    exit 1
fi

# 自动选择显存占用最少的GPU
GPU_ID=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | \
         sort -t',' -k2 -n | head -1 | cut -d',' -f1 | tr -d ' ')
export NVIDIA_VISIBLE_DEVICES=$GPU_ID
echo "✅ 选择GPU: $GPU_ID"

# 检查端口
PORT=${PORT:-8000}
if ss -tlnp | grep -q ":$PORT "; then
    echo "❌ 端口 $PORT 已被占用"
    exit 1
fi
export PORT=$PORT

# 检查模型
if [ ! -d "pretrained_models/SoulX-Podcast-1.7B" ]; then
    echo "⏳ 下载模型..."
    pip install -U huggingface_hub -q
    huggingface-cli download --resume-download Soul-AILab/SoulX-Podcast-1.7B \
        --local-dir pretrained_models/SoulX-Podcast-1.7B
fi

# 创建.env
cat > .env << EOF
PORT=$PORT
NVIDIA_VISIBLE_DEVICES=$GPU_ID
MODEL_PATH=/app/pretrained_models/SoulX-Podcast-1.7B
LLM_ENGINE=hf
FP16_FLOW=false
MAX_CONCURRENT_TASKS=2
EOF

# 启动
echo "🚀 启动服务..."
docker compose up -d --build

echo ""
echo "=========================="
echo "✅ 服务已启动"
echo "📍 UI:      http://0.0.0.0:$PORT"
echo "📍 API:     http://0.0.0.0:$PORT/docs"
echo "📍 MCP:     python mcp_server.py"
echo "📍 GPU:     $GPU_ID"
echo "=========================="
