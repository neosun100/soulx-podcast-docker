# SoulX-Podcast Docker 部署指南

## 快速开始

```bash
# 一键启动（自动选择最空闲GPU）
./start.sh
```

## 访问方式

| 模式 | 地址 | 说明 |
|------|------|------|
| UI | http://0.0.0.0:8000 | Web 界面 |
| API | http://0.0.0.0:8000/docs | Swagger 文档 |
| MCP | `python mcp_server.py` | 程序化接口 |

## 手动部署

```bash
# 1. 下载模型
huggingface-cli download Soul-AILab/SoulX-Podcast-1.7B \
    --local-dir pretrained_models/SoulX-Podcast-1.7B

# 2. 配置环境变量
cp .env.example .env
# 编辑 .env 设置 GPU ID 和端口

# 3. 启动服务
docker compose up -d
```

## API 使用

### 健康检查
```bash
curl http://localhost:8000/health
```

### 生成语音
```bash
curl -X POST "http://localhost:8000/api/generate" \
  -F "prompt_audio=@speaker1.wav" \
  -F "prompt_audio=@speaker2.wav" \
  -F "prompt_texts=说话人1的参考文本" \
  -F "prompt_texts=说话人2的参考文本" \
  -F "dialogue_text=[S1]你好！[S2]你好，很高兴见到你！" \
  -F "seed=1988" \
  -o output.wav
```

### GPU 状态
```bash
curl http://localhost:8000/api/gpu
```

## MCP 使用

参见 [MCP_GUIDE.md](MCP_GUIDE.md)

## 环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| PORT | 8000 | 服务端口 |
| NVIDIA_VISIBLE_DEVICES | 0 | GPU ID |
| MODEL_PATH | pretrained_models/SoulX-Podcast-1.7B | 模型路径 |
| LLM_ENGINE | hf | 推理引擎 (hf/vllm) |
| FP16_FLOW | false | 是否使用 FP16 |

## 方言支持

- 四川话: `<|Sichuan|>`
- 粤语: `<|Yue|>`
- 河南话: `<|Henan|>`

## 副语言标签

- `<|laughter|>` - 笑声
- `<|sigh|>` - 叹气
- `<|breathing|>` - 呼吸
- `<|coughing|>` - 咳嗽
- `<|throat_clearing|>` - 清嗓

## 故障排除

```bash
# 查看日志
docker logs soulx-podcast

# 重启服务
docker compose restart

# 停止服务
docker compose down
```
