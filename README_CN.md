[English](README.md) | [简体中文](README_CN.md) | [繁體中文](README_TW.md) | [日本語](README_JP.md)

<div align="center">
  <img src="assets/SoulX-Podcast-log.jpg" alt="SoulX-Podcast Logo" width="400">
  
  # SoulX-Podcast
  
  **真实感长篇播客语音合成 - 支持方言与副语言多样性**
  
  [![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
  [![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker)](https://hub.docker.com)
  [![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python)](https://python.org)
  [![HuggingFace](https://img.shields.io/badge/🤗%20Model-SoulX--Podcast-yellow)](https://huggingface.co/Soul-AILab/SoulX-Podcast-1.7B)
  
  🎙️ 多人播客生成 | 🗣️ 零样本语音克隆 | 🌍 方言支持 | 😄 副语言控制
</div>

---

## ✨ 功能特性

- **多轮多人对话** - 生成自然的播客风格对话
- **零样本语音克隆** - 仅需参考音频即可克隆任意声音
- **方言支持** - 四川话、粤语、河南话
- **副语言控制** - 添加笑声、叹气、呼吸等增强真实感
- **单人TTS** - 同时支持单说话人语音合成
- **Docker就绪** - 一键部署，支持GPU
- **三种访问模式** - Web UI + REST API + MCP Server

## 🚀 快速开始

### 一键Docker启动（推荐）

```bash
git clone https://github.com/neolee7300/soulx-podcast-docker.git
cd soulx-podcast-docker
./start.sh
```

访问: http://localhost:8000

### 手动Docker启动

```bash
# 先下载模型
pip install huggingface_hub
huggingface-cli download Soul-AILab/SoulX-Podcast-1.7B --local-dir pretrained_models/SoulX-Podcast-1.7B

# 启动服务
docker compose up -d
```

## 📦 安装部署

### 前置条件

- NVIDIA GPU（8GB+ 显存）
- Docker + nvidia-container-toolkit
- 或: Python 3.11+, CUDA 12.x

### 方式一：Docker部署（推荐）

```bash
# 克隆仓库
git clone https://github.com/neolee7300/soulx-podcast-docker.git
cd soulx-podcast-docker

# 下载模型
huggingface-cli download Soul-AILab/SoulX-Podcast-1.7B \
    --local-dir pretrained_models/SoulX-Podcast-1.7B

# 配置环境变量
cp .env.example .env
# 编辑 .env 设置 GPU_ID 和端口

# 构建并启动
docker compose up -d --build

# 查看日志
docker logs -f soulx-podcast
```

### 方式二：直接Python运行

```bash
# 创建环境
conda create -n soulxpodcast python=3.11 -y
conda activate soulxpodcast

# 安装依赖
pip install -r requirements.txt

# 下载模型
huggingface-cli download Soul-AILab/SoulX-Podcast-1.7B \
    --local-dir pretrained_models/SoulX-Podcast-1.7B

# 启动服务
python app.py
```

## ⚙️ 配置说明

### 环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `PORT` | 8000 | 服务端口 |
| `NVIDIA_VISIBLE_DEVICES` | 0 | GPU ID |
| `MODEL_PATH` | pretrained_models/SoulX-Podcast-1.7B | 模型路径 |
| `LLM_ENGINE` | hf | 推理引擎 (hf/vllm) |
| `FP16_FLOW` | false | 是否启用FP16 |

### docker-compose.yml

```yaml
services:
  soulx-podcast:
    build: .
    runtime: nvidia
    ports:
      - "0.0.0.0:${PORT:-8000}:8000"
    environment:
      - NVIDIA_VISIBLE_DEVICES=${NVIDIA_VISIBLE_DEVICES:-0}
      - MODEL_PATH=/app/pretrained_models/SoulX-Podcast-1.7B
    volumes:
      - ./pretrained_models:/app/pretrained_models:ro
      - ./outputs:/app/api/outputs
    restart: unless-stopped
```

## 📖 使用方法

### Web UI

访问 http://localhost:8000 使用网页界面：

1. 上传说话人1的参考音频（必需）
2. 输入说话人1的参考文本
3. 可选添加说话人2
4. 输入对话文本，使用 `[S1]` 和 `[S2]` 标签
5. 点击生成

### REST API

```bash
# 健康检查
curl http://localhost:8000/health

# 生成播客
curl -X POST "http://localhost:8000/api/generate" \
  -F "prompt_audio=@speaker1.wav" \
  -F "prompt_audio=@speaker2.wav" \
  -F "prompt_texts=说话人1的参考文本" \
  -F "prompt_texts=说话人2的参考文本" \
  -F "dialogue_text=[S1]你好！[S2]你好呀！" \
  -F "seed=1988" \
  -o output.wav
```

### API文档

Swagger UI: http://localhost:8000/docs

### MCP Server

```bash
python mcp_server.py
```

详见 [MCP_GUIDE.md](MCP_GUIDE.md)

## 🎭 特色功能

### 方言前缀

| 方言 | 前缀 |
|------|------|
| 四川话 | `<\|Sichuan\|>` |
| 粤语 | `<\|Yue\|>` |
| 河南话 | `<\|Henan\|>` |

### 副语言标签

在对话文本中使用：
- `<|laughter|>` - 笑声
- `<|sigh|>` - 叹气
- `<|breathing|>` - 呼吸
- `<|coughing|>` - 咳嗽
- `<|throat_clearing|>` - 清嗓

### 示例

```
[S1] 大家好！<|laughter|> 欢迎收听我们的播客！
[S2] <|Sichuan|> 各位好，今天我们来摆哈AI技术。
[S1] 是的，AI发展真的太快了！<|sigh|>
```

## 🏗️ 项目结构

```
soulx-podcast-docker/
├── app.py                 # FastAPI主应用
├── mcp_server.py          # MCP服务器
├── Dockerfile             # Docker构建文件
├── docker-compose.yml     # Docker Compose配置
├── start.sh               # 一键启动脚本
├── requirements.txt       # Python依赖
├── soulxpodcast/          # 核心模型代码
├── api/                   # API工具
├── example/               # 示例音频和脚本
└── pretrained_models/     # 模型权重（需单独下载）
```

## 🛠️ 技术栈

- **模型**: SoulX-Podcast 1.7B (基于Qwen3)
- **框架**: FastAPI, PyTorch
- **音频**: s3tokenizer, HiFi-GAN
- **部署**: Docker, nvidia-container-toolkit

## 🤝 贡献指南

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/amazing`)
3. 提交更改 (`git commit -m 'Add amazing feature'`)
4. 推送到分支 (`git push origin feature/amazing`)
5. 提交 Pull Request

## 📋 更新日志

### v1.0.1 (2024-12-19)
- 添加单人TTS支持
- UI添加功能提示
- 改进表单验证

### v1.0.0 (2024-12-18)
- 初始Docker部署
- Web UI + REST API + MCP支持
- 多语言UI (中/英/繁/日)

## 📄 许可证

本项目采用 Apache 2.0 许可证 - 详见 [LICENSE](LICENSE)

## 🙏 致谢

- [Soul-AILab](https://github.com/Soul-AILab/SoulX-Podcast) - 原始SoulX-Podcast模型
- [FlashCosyVoice](https://github.com/xingchensong/FlashCosyVoice) - 技术参考

---

## ⭐ Star History

[![Star History Chart](https://api.star-history.com/svg?repos=neolee7300/soulx-podcast-docker&type=Date)](https://star-history.com/#neolee7300/soulx-podcast-docker)

## 📱 关注公众号

<div align="center">
  <img src="https://img.aws.xin/uPic/扫码_搜索联合传播样式-标准色版.png" alt="公众号" width="300">
</div>
