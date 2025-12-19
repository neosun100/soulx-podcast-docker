# SoulX-Podcast MCP 使用指南

## 简介

SoulX-Podcast 提供 MCP (Model Context Protocol) 接口，允许通过程序化方式调用播客语音合成功能。

## 配置

将 `mcp_config.json` 添加到你的 MCP 客户端配置中：

```json
{
  "mcpServers": {
    "soulx-podcast": {
      "command": "python",
      "args": ["mcp_server.py"],
      "cwd": "/path/to/SoulX-Podcast",
      "env": {
        "MODEL_PATH": "pretrained_models/SoulX-Podcast-1.7B"
      }
    }
  }
}
```

## 可用工具

### 1. generate_podcast

生成播客语音。

**参数：**
| 参数 | 类型 | 必需 | 说明 |
|------|------|------|------|
| prompt_audio_paths | List[str] | ✅ | 参考音频路径列表 |
| prompt_texts | List[str] | ✅ | 参考文本列表 |
| dialogue_text | str | ✅ | 对话文本 [S1]xxx[S2]xxx |
| dialect_prompts | List[str] | ❌ | 方言提示 |
| seed | int | ❌ | 随机种子，默认1988 |
| output_path | str | ❌ | 输出路径 |

**示例：**
```python
result = await mcp.call_tool("generate_podcast", {
    "prompt_audio_paths": ["speaker1.wav", "speaker2.wav"],
    "prompt_texts": ["说话人1的参考文本", "说话人2的参考文本"],
    "dialogue_text": "[S1]你好！[S2]你好，很高兴见到你！",
    "seed": 1988
})
```

**返回：**
```json
{
    "status": "success",
    "output_path": "/path/to/output.wav",
    "duration": "5.23s",
    "sample_rate": 24000
}
```

### 2. get_gpu_status

获取 GPU 状态。

**示例：**
```python
status = await mcp.call_tool("get_gpu_status", {})
```

**返回：**
```json
{
    "available": true,
    "device": "NVIDIA L40S",
    "memory_allocated_gb": 8.5,
    "memory_reserved_gb": 10.2,
    "model_loaded": true
}
```

### 3. clear_gpu_cache

清理 GPU 缓存。

### 4. list_example_audios

列出示例音频文件。

### 5. get_dialect_examples

获取方言提示示例和副语言标签。

## 方言支持

| 方言 | 前缀 |
|------|------|
| 四川话 | `<\|Sichuan\|>` |
| 粤语 | `<\|Yue\|>` |
| 河南话 | `<\|Henan\|>` |

## 副语言标签

在对话文本中可使用：
- `<|laughter|>` - 笑声
- `<|sigh|>` - 叹气
- `<|breathing|>` - 呼吸
- `<|coughing|>` - 咳嗽
- `<|throat_clearing|>` - 清嗓

## 与 API 的区别

| 特性 | MCP | API |
|------|-----|-----|
| 调用方式 | 程序化工具调用 | HTTP 请求 |
| 文件传输 | 本地路径 | 上传文件 |
| 适用场景 | AI Agent 集成 | Web 应用 |
| 状态管理 | 共享 GPU 管理器 | 共享 GPU 管理器 |

## 错误处理

所有工具返回统一格式：
```json
{
    "status": "success|error",
    "error": "错误信息（仅失败时）",
    ...
}
```
