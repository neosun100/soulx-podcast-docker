[English](README.md) | [简体中文](README_CN.md) | [繁體中文](README_TW.md) | [日本語](README_JP.md)

<div align="center">
  <img src="assets/SoulX-Podcast-log.jpg" alt="SoulX-Podcast Logo" width="400">
  
  # SoulX-Podcast
  
  **Realistic Long-form Podcast Speech Synthesis with Dialectal and Paralinguistic Diversity**
  
  [![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
  [![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker)](https://hub.docker.com)
  [![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python)](https://python.org)
  [![HuggingFace](https://img.shields.io/badge/🤗%20Model-SoulX--Podcast-yellow)](https://huggingface.co/Soul-AILab/SoulX-Podcast-1.7B)
  
  🎙️ Multi-speaker Podcast Generation | 🗣️ Zero-shot Voice Cloning | 🌍 Dialect Support | 😄 Paralinguistic Controls
</div>

---

## ✨ Features

- **Multi-turn Multi-speaker Dialogue** - Generate natural podcast-style conversations
- **Zero-shot Voice Cloning** - Clone any voice with just a reference audio
- **Dialect Support** - Sichuanese, Cantonese, Henanese dialects
- **Paralinguistic Controls** - Add laughter, sighs, breathing for realism
- **Monologue TTS** - Also supports single-speaker text-to-speech
- **Docker Ready** - One-click deployment with GPU support
- **Triple Access Modes** - Web UI + REST API + MCP Server

## 🚀 Quick Start

### One-Click Docker Start (Recommended)

```bash
git clone https://github.com/neolee7300/soulx-podcast-docker.git
cd soulx-podcast-docker
./start.sh
```

Access: http://localhost:8000

### Manual Docker

```bash
# Download model first
pip install huggingface_hub
huggingface-cli download Soul-AILab/SoulX-Podcast-1.7B --local-dir pretrained_models/SoulX-Podcast-1.7B

# Start with docker-compose
docker compose up -d
```

## 📦 Installation

### Prerequisites

- NVIDIA GPU with 8GB+ VRAM
- Docker with nvidia-container-toolkit
- Or: Python 3.11+, CUDA 12.x

### Method 1: Docker (Recommended)

```bash
# Clone repository
git clone https://github.com/neolee7300/soulx-podcast-docker.git
cd soulx-podcast-docker

# Download model
huggingface-cli download Soul-AILab/SoulX-Podcast-1.7B \
    --local-dir pretrained_models/SoulX-Podcast-1.7B

# Configure environment
cp .env.example .env
# Edit .env to set GPU_ID and PORT

# Build and start
docker compose up -d --build

# Check logs
docker logs -f soulx-podcast
```

### Method 2: Direct Python

```bash
# Create environment
conda create -n soulxpodcast python=3.11 -y
conda activate soulxpodcast

# Install dependencies
pip install -r requirements.txt

# Download model
huggingface-cli download Soul-AILab/SoulX-Podcast-1.7B \
    --local-dir pretrained_models/SoulX-Podcast-1.7B

# Start service
python app.py
```

## ⚙️ Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `PORT` | 8000 | Service port |
| `NVIDIA_VISIBLE_DEVICES` | 0 | GPU ID |
| `MODEL_PATH` | pretrained_models/SoulX-Podcast-1.7B | Model path |
| `LLM_ENGINE` | hf | Inference engine (hf/vllm) |
| `FP16_FLOW` | false | Enable FP16 for flow model |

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

## 📖 Usage

### Web UI

Visit http://localhost:8000 for the web interface:

1. Upload reference audio for Speaker 1 (required)
2. Enter reference text for Speaker 1
3. Optionally add Speaker 2
4. Enter dialogue text with `[S1]` and `[S2]` tags
5. Click Generate

### REST API

```bash
# Health check
curl http://localhost:8000/health

# Generate podcast
curl -X POST "http://localhost:8000/api/generate" \
  -F "prompt_audio=@speaker1.wav" \
  -F "prompt_audio=@speaker2.wav" \
  -F "prompt_texts=Reference text for speaker 1" \
  -F "prompt_texts=Reference text for speaker 2" \
  -F "dialogue_text=[S1]Hello![S2]Hi there!" \
  -F "seed=1988" \
  -o output.wav
```

### API Documentation

Swagger UI: http://localhost:8000/docs

### MCP Server

```bash
python mcp_server.py
```

See [MCP_GUIDE.md](MCP_GUIDE.md) for details.

## 🎭 Special Features

### Dialect Prefixes

| Dialect | Prefix |
|---------|--------|
| Sichuanese | `<\|Sichuan\|>` |
| Cantonese | `<\|Yue\|>` |
| Henanese | `<\|Henan\|>` |

### Paralinguistic Tags

Use in dialogue text:
- `<|laughter|>` - Laughter
- `<|sigh|>` - Sigh
- `<|breathing|>` - Breathing
- `<|coughing|>` - Coughing
- `<|throat_clearing|>` - Throat clearing

### Example

```
[S1] Hello everyone! <|laughter|> Welcome to our podcast!
[S2] <|Sichuan|> 大家好，今天我们来聊聊AI技术。
[S1] Yes, AI is developing so fast! <|sigh|>
```

## 🏗️ Project Structure

```
soulx-podcast-docker/
├── app.py                 # Main FastAPI application
├── mcp_server.py          # MCP server
├── Dockerfile             # Docker build file
├── docker-compose.yml     # Docker compose config
├── start.sh               # One-click start script
├── requirements.txt       # Python dependencies
├── soulxpodcast/          # Core model code
├── api/                   # API utilities
├── example/               # Example audio & scripts
└── pretrained_models/     # Model weights (download separately)
```

## 🛠️ Tech Stack

- **Model**: SoulX-Podcast 1.7B (Qwen3-based)
- **Framework**: FastAPI, PyTorch
- **Audio**: s3tokenizer, HiFi-GAN
- **Deployment**: Docker, nvidia-container-toolkit

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing`)
5. Open Pull Request

## 📋 Changelog

### v1.0.1 (2024-12-19)
- Added single-speaker TTS support
- Added feature tips in UI
- Improved form validation

### v1.0.0 (2024-12-18)
- Initial Docker deployment
- Web UI + REST API + MCP support
- Multi-language UI (EN/CN/TW/JP)

## 📄 License

This project is licensed under the Apache 2.0 License - see [LICENSE](LICENSE) for details.

## 🙏 Acknowledgments

- [Soul-AILab](https://github.com/Soul-AILab/SoulX-Podcast) - Original SoulX-Podcast model
- [FlashCosyVoice](https://github.com/xingchensong/FlashCosyVoice) - Technical reference

---

## ⭐ Star History

[![Star History Chart](https://api.star-history.com/svg?repos=neolee7300/soulx-podcast-docker&type=Date)](https://star-history.com/#neolee7300/soulx-podcast-docker)

## 📱 Follow Us

<div align="center">
  <img src="https://img.aws.xin/uPic/扫码_搜索联合传播样式-标准色版.png" alt="WeChat" width="300">
</div>
