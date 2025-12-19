[English](README.md) | [简体中文](README_CN.md) | [繁體中文](README_TW.md) | [日本語](README_JP.md)

<div align="center">
  <img src="assets/SoulX-Podcast-log.jpg" alt="SoulX-Podcast Logo" width="400">
  
  # SoulX-Podcast
  
  **真實感長篇播客語音合成 - 支援方言與副語言多樣性**
  
  [![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
  [![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker)](https://hub.docker.com)
  [![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python)](https://python.org)
  [![HuggingFace](https://img.shields.io/badge/🤗%20Model-SoulX--Podcast-yellow)](https://huggingface.co/Soul-AILab/SoulX-Podcast-1.7B)
  
  🎙️ 多人播客生成 | 🗣️ 零樣本語音克隆 | 🌍 方言支援 | 😄 副語言控制
</div>

---

## ✨ 功能特性

- **多輪多人對話** - 生成自然的播客風格對話
- **零樣本語音克隆** - 僅需參考音頻即可克隆任意聲音
- **方言支援** - 四川話、粵語、河南話
- **副語言控制** - 添加笑聲、嘆氣、呼吸等增強真實感
- **單人TTS** - 同時支援單說話人語音合成
- **Docker就緒** - 一鍵部署，支援GPU
- **三種訪問模式** - Web UI + REST API + MCP Server

## 🚀 快速開始

### 一鍵Docker啟動（推薦）

```bash
git clone https://github.com/neolee7300/soulx-podcast-docker.git
cd soulx-podcast-docker
./start.sh
```

訪問: http://localhost:8000

### 手動Docker啟動

```bash
# 先下載模型
pip install huggingface_hub
huggingface-cli download Soul-AILab/SoulX-Podcast-1.7B --local-dir pretrained_models/SoulX-Podcast-1.7B

# 啟動服務
docker compose up -d
```

## 📦 安裝部署

### 前置條件

- NVIDIA GPU（8GB+ 顯存）
- Docker + nvidia-container-toolkit
- 或: Python 3.11+, CUDA 12.x

### 方式一：Docker部署（推薦）

```bash
# 克隆倉庫
git clone https://github.com/neolee7300/soulx-podcast-docker.git
cd soulx-podcast-docker

# 下載模型
huggingface-cli download Soul-AILab/SoulX-Podcast-1.7B \
    --local-dir pretrained_models/SoulX-Podcast-1.7B

# 配置環境變量
cp .env.example .env
# 編輯 .env 設置 GPU_ID 和端口

# 構建並啟動
docker compose up -d --build

# 查看日誌
docker logs -f soulx-podcast
```

### 方式二：直接Python運行

```bash
# 創建環境
conda create -n soulxpodcast python=3.11 -y
conda activate soulxpodcast

# 安裝依賴
pip install -r requirements.txt

# 下載模型
huggingface-cli download Soul-AILab/SoulX-Podcast-1.7B \
    --local-dir pretrained_models/SoulX-Podcast-1.7B

# 啟動服務
python app.py
```

## ⚙️ 配置說明

### 環境變量

| 變量 | 默認值 | 說明 |
|------|--------|------|
| `PORT` | 8000 | 服務端口 |
| `NVIDIA_VISIBLE_DEVICES` | 0 | GPU ID |
| `MODEL_PATH` | pretrained_models/SoulX-Podcast-1.7B | 模型路徑 |
| `LLM_ENGINE` | hf | 推理引擎 (hf/vllm) |
| `FP16_FLOW` | false | 是否啟用FP16 |

## 📖 使用方法

### Web UI

訪問 http://localhost:8000 使用網頁界面：

1. 上傳說話人1的參考音頻（必需）
2. 輸入說話人1的參考文本
3. 可選添加說話人2
4. 輸入對話文本，使用 `[S1]` 和 `[S2]` 標籤
5. 點擊生成

### REST API

```bash
# 健康檢查
curl http://localhost:8000/health

# 生成播客
curl -X POST "http://localhost:8000/api/generate" \
  -F "prompt_audio=@speaker1.wav" \
  -F "prompt_audio=@speaker2.wav" \
  -F "prompt_texts=說話人1的參考文本" \
  -F "prompt_texts=說話人2的參考文本" \
  -F "dialogue_text=[S1]你好！[S2]你好呀！" \
  -F "seed=1988" \
  -o output.wav
```

### API文檔

Swagger UI: http://localhost:8000/docs

## 🎭 特色功能

### 方言前綴

| 方言 | 前綴 |
|------|------|
| 四川話 | `<\|Sichuan\|>` |
| 粵語 | `<\|Yue\|>` |
| 河南話 | `<\|Henan\|>` |

### 副語言標籤

- `<|laughter|>` - 笑聲
- `<|sigh|>` - 嘆氣
- `<|breathing|>` - 呼吸
- `<|coughing|>` - 咳嗽
- `<|throat_clearing|>` - 清嗓

## 🛠️ 技術棧

- **模型**: SoulX-Podcast 1.7B (基於Qwen3)
- **框架**: FastAPI, PyTorch
- **音頻**: s3tokenizer, HiFi-GAN
- **部署**: Docker, nvidia-container-toolkit

## 📋 更新日誌

### v1.0.1 (2024-12-19)
- 添加單人TTS支援
- UI添加功能提示

### v1.0.0 (2024-12-18)
- 初始Docker部署
- Web UI + REST API + MCP支援

## 📄 許可證

本項目採用 Apache 2.0 許可證 - 詳見 [LICENSE](LICENSE)

## 🙏 致謝

- [Soul-AILab](https://github.com/Soul-AILab/SoulX-Podcast) - 原始SoulX-Podcast模型

---

## ⭐ Star History

[![Star History Chart](https://api.star-history.com/svg?repos=neolee7300/soulx-podcast-docker&type=Date)](https://star-history.com/#neolee7300/soulx-podcast-docker)

## 📱 關注公眾號

<div align="center">
  <img src="https://img.aws.xin/uPic/扫码_搜索联合传播样式-标准色版.png" alt="公眾號" width="300">
</div>
