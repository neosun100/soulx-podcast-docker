[English](README.md) | [简体中文](README_CN.md) | [繁體中文](README_TW.md) | [日本語](README_JP.md)

<div align="center">
  <img src="assets/SoulX-Podcast-log.jpg" alt="SoulX-Podcast Logo" width="400">
  
  # SoulX-Podcast
  
  **リアルな長編ポッドキャスト音声合成 - 方言とパラ言語の多様性をサポート**
  
  [![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
  [![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker)](https://hub.docker.com)
  [![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python)](https://python.org)
  [![HuggingFace](https://img.shields.io/badge/🤗%20Model-SoulX--Podcast-yellow)](https://huggingface.co/Soul-AILab/SoulX-Podcast-1.7B)
  
  🎙️ マルチスピーカー生成 | 🗣️ ゼロショット音声クローン | 🌍 方言サポート | 😄 パラ言語制御
</div>

---

## ✨ 機能

- **マルチターン・マルチスピーカー対話** - 自然なポッドキャストスタイルの会話を生成
- **ゼロショット音声クローン** - 参照音声だけで任意の声をクローン
- **方言サポート** - 四川語、広東語、河南語
- **パラ言語制御** - 笑い声、ため息、呼吸などでリアリティを向上
- **モノローグTTS** - 単一話者の音声合成もサポート
- **Docker対応** - ワンクリックでGPUサポート付きデプロイ
- **3つのアクセスモード** - Web UI + REST API + MCP Server

## 🚀 クイックスタート

### ワンクリックDocker起動（推奨）

```bash
git clone https://github.com/neolee7300/soulx-podcast-docker.git
cd soulx-podcast-docker
./start.sh
```

アクセス: http://localhost:8000

### 手動Docker起動

```bash
# まずモデルをダウンロード
pip install huggingface_hub
huggingface-cli download Soul-AILab/SoulX-Podcast-1.7B --local-dir pretrained_models/SoulX-Podcast-1.7B

# サービス起動
docker compose up -d
```

## 📦 インストール

### 前提条件

- NVIDIA GPU（8GB以上のVRAM）
- Docker + nvidia-container-toolkit
- または: Python 3.11+, CUDA 12.x

### 方法1：Dockerデプロイ（推奨）

```bash
# リポジトリをクローン
git clone https://github.com/neolee7300/soulx-podcast-docker.git
cd soulx-podcast-docker

# モデルをダウンロード
huggingface-cli download Soul-AILab/SoulX-Podcast-1.7B \
    --local-dir pretrained_models/SoulX-Podcast-1.7B

# 環境変数を設定
cp .env.example .env
# .envを編集してGPU_IDとポートを設定

# ビルドして起動
docker compose up -d --build

# ログを確認
docker logs -f soulx-podcast
```

### 方法2：Python直接実行

```bash
# 環境を作成
conda create -n soulxpodcast python=3.11 -y
conda activate soulxpodcast

# 依存関係をインストール
pip install -r requirements.txt

# モデルをダウンロード
huggingface-cli download Soul-AILab/SoulX-Podcast-1.7B \
    --local-dir pretrained_models/SoulX-Podcast-1.7B

# サービスを起動
python app.py
```

## ⚙️ 設定

### 環境変数

| 変数 | デフォルト | 説明 |
|------|-----------|------|
| `PORT` | 8000 | サービスポート |
| `NVIDIA_VISIBLE_DEVICES` | 0 | GPU ID |
| `MODEL_PATH` | pretrained_models/SoulX-Podcast-1.7B | モデルパス |
| `LLM_ENGINE` | hf | 推論エンジン (hf/vllm) |
| `FP16_FLOW` | false | FP16を有効化 |

## 📖 使用方法

### Web UI

http://localhost:8000 にアクセス：

1. スピーカー1の参照音声をアップロード（必須）
2. スピーカー1の参照テキストを入力
3. オプションでスピーカー2を追加
4. `[S1]`と`[S2]`タグで対話テキストを入力
5. 生成をクリック

### REST API

```bash
# ヘルスチェック
curl http://localhost:8000/health

# ポッドキャスト生成
curl -X POST "http://localhost:8000/api/generate" \
  -F "prompt_audio=@speaker1.wav" \
  -F "prompt_audio=@speaker2.wav" \
  -F "prompt_texts=スピーカー1の参照テキスト" \
  -F "prompt_texts=スピーカー2の参照テキスト" \
  -F "dialogue_text=[S1]こんにちは！[S2]やあ！" \
  -F "seed=1988" \
  -o output.wav
```

### APIドキュメント

Swagger UI: http://localhost:8000/docs

## 🎭 特別機能

### 方言プレフィックス

| 方言 | プレフィックス |
|------|---------------|
| 四川語 | `<\|Sichuan\|>` |
| 広東語 | `<\|Yue\|>` |
| 河南語 | `<\|Henan\|>` |

### パラ言語タグ

- `<|laughter|>` - 笑い声
- `<|sigh|>` - ため息
- `<|breathing|>` - 呼吸
- `<|coughing|>` - 咳
- `<|throat_clearing|>` - 咳払い

## 🛠️ 技術スタック

- **モデル**: SoulX-Podcast 1.7B (Qwen3ベース)
- **フレームワーク**: FastAPI, PyTorch
- **オーディオ**: s3tokenizer, HiFi-GAN
- **デプロイ**: Docker, nvidia-container-toolkit

## 📋 変更履歴

### v1.0.1 (2024-12-19)
- 単一話者TTSサポートを追加
- UIに機能ヒントを追加

### v1.0.0 (2024-12-18)
- 初期Dockerデプロイ
- Web UI + REST API + MCPサポート

## 📄 ライセンス

このプロジェクトはApache 2.0ライセンスの下でライセンスされています - 詳細は[LICENSE](LICENSE)を参照

## 🙏 謝辞

- [Soul-AILab](https://github.com/Soul-AILab/SoulX-Podcast) - オリジナルSoulX-Podcastモデル

---

## ⭐ Star History

[![Star History Chart](https://api.star-history.com/svg?repos=neolee7300/soulx-podcast-docker&type=Date)](https://star-history.com/#neolee7300/soulx-podcast-docker)

## 📱 フォローする

<div align="center">
  <img src="https://img.aws.xin/uPic/扫码_搜索联合传播样式-标准色版.png" alt="WeChat" width="300">
</div>
