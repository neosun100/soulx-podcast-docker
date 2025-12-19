"""
SoulX-Podcast 统一服务入口
UI + API + MCP 三合一
"""
import os
import re
import json
import logging
import asyncio
from pathlib import Path
from typing import List, Optional
from contextlib import asynccontextmanager

import torch
import numpy as np
import random
import s3tokenizer
import scipy.io.wavfile as wavfile
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 全局模型实例
model = None
dataset = None
config = None

# 国际化文本
I18N = {
    "zh-CN": {
        "title": "SoulX-Podcast 播客语音合成",
        "spk1_audio": "说话人1 参考音频",
        "spk1_text": "说话人1 参考文本",
        "spk1_dialect": "说话人1 方言提示",
        "spk2_audio": "说话人2 参考音频",
        "spk2_text": "说话人2 参考文本",
        "spk2_dialect": "说话人2 方言提示",
        "dialogue": "对话文本",
        "dialogue_hint": "[S1]文本[S2]文本...",
        "generate": "生成语音",
        "seed": "随机种子",
        "gpu_status": "GPU状态",
        "offload": "释放显存",
        "params": "参数设置",
        "result": "生成结果",
        "processing": "处理中...",
    },
    "en": {
        "title": "SoulX-Podcast Speech Synthesis",
        "spk1_audio": "Speaker 1 Reference Audio",
        "spk1_text": "Speaker 1 Reference Text",
        "spk1_dialect": "Speaker 1 Dialect Prompt",
        "spk2_audio": "Speaker 2 Reference Audio",
        "spk2_text": "Speaker 2 Reference Text",
        "spk2_dialect": "Speaker 2 Dialect Prompt",
        "dialogue": "Dialogue Text",
        "dialogue_hint": "[S1]text[S2]text...",
        "generate": "Generate",
        "seed": "Seed",
        "gpu_status": "GPU Status",
        "offload": "Offload GPU",
        "params": "Parameters",
        "result": "Result",
        "processing": "Processing...",
    },
    "zh-TW": {
        "title": "SoulX-Podcast 播客語音合成",
        "spk1_audio": "說話人1 參考音頻",
        "spk1_text": "說話人1 參考文本",
        "spk1_dialect": "說話人1 方言提示",
        "spk2_audio": "說話人2 參考音頻",
        "spk2_text": "說話人2 參考文本",
        "spk2_dialect": "說話人2 方言提示",
        "dialogue": "對話文本",
        "dialogue_hint": "[S1]文本[S2]文本...",
        "generate": "生成語音",
        "seed": "隨機種子",
        "gpu_status": "GPU狀態",
        "offload": "釋放顯存",
        "params": "參數設置",
        "result": "生成結果",
        "processing": "處理中...",
    },
    "ja": {
        "title": "SoulX-Podcast ポッドキャスト音声合成",
        "spk1_audio": "話者1 参照音声",
        "spk1_text": "話者1 参照テキスト",
        "spk1_dialect": "話者1 方言プロンプト",
        "spk2_audio": "話者2 参照音声",
        "spk2_text": "話者2 参照テキスト",
        "spk2_dialect": "話者2 方言プロンプト",
        "dialogue": "対話テキスト",
        "dialogue_hint": "[S1]テキスト[S2]テキスト...",
        "generate": "生成",
        "seed": "シード",
        "gpu_status": "GPU状態",
        "offload": "GPUオフロード",
        "params": "パラメータ",
        "result": "結果",
        "processing": "処理中...",
    },
}


def load_model():
    """启动时加载模型到GPU"""
    global model, dataset, config
    
    from soulxpodcast.models.soulxpodcast import SoulXPodcast
    from soulxpodcast.config import Config, SoulXPodcastLLMConfig
    from soulxpodcast.utils.dataloader import PodcastInferHandler
    
    model_path = os.getenv("MODEL_PATH", "pretrained_models/SoulX-Podcast-1.7B")
    llm_engine = os.getenv("LLM_ENGINE", "hf")
    fp16_flow = os.getenv("FP16_FLOW", "false").lower() == "true"
    
    logger.info(f"Loading model from {model_path}...")
    
    hf_config = SoulXPodcastLLMConfig.from_initial_and_json(
        initial_values={"fp16_flow": fp16_flow},
        json_file=f"{model_path}/soulxpodcast_config.json"
    )
    
    config = Config(
        model=model_path,
        enforce_eager=True,
        llm_engine=llm_engine,
        hf_config=hf_config
    )
    
    model = SoulXPodcast(config)
    dataset = PodcastInferHandler(model.llm.tokenizer, None, config)
    
    logger.info("Model loaded successfully!")


def get_gpu_status():
    """获取GPU状态"""
    if not torch.cuda.is_available():
        return {"available": False}
    
    return {
        "available": True,
        "device": torch.cuda.get_device_name(0),
        "memory_allocated": f"{torch.cuda.memory_allocated() / 1024**3:.2f} GB",
        "memory_reserved": f"{torch.cuda.memory_reserved() / 1024**3:.2f} GB",
    }


def generate_audio(
    prompt_audio_paths: List[str],
    prompt_texts: List[str],
    dialogue_text: str,
    dialect_prompts: List[str] = None,
    seed: int = 1988,
):
    """生成音频"""
    global model, dataset, config
    from soulxpodcast.config import SamplingParams
    
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    
    # 解析对话
    target_text_list = re.findall(r"(\[S[0-9]\][^\[\]]*)", dialogue_text)
    target_text_list = [t.strip() for t in target_text_list if t.strip()]
    
    spks, texts = [], []
    for target_text in target_text_list:
        match = re.match(r'(\[S[1-9]\])(.+)', target_text)
        if match:
            spks.append(int(match.group(1)[2]) - 1)
            texts.append(match.group(2))
    
    # 构建数据
    dataitem = {
        "key": "001",
        "prompt_text": prompt_texts,
        "prompt_wav": prompt_audio_paths,
        "text": texts,
        "spk": spks,
    }
    
    use_dialect = dialect_prompts and any(d.strip() for d in dialect_prompts)
    if use_dialect:
        dataitem["dialect_prompt_text"] = dialect_prompts
    
    dataset.update_datasource([dataitem])
    data = dataset[0]
    
    # 准备输入
    prompt_mels_for_llm, prompt_mels_lens_for_llm = s3tokenizer.padding(data["log_mel"])
    
    processed_data = {
        "prompt_mels_for_llm": prompt_mels_for_llm,
        "prompt_mels_lens_for_llm": prompt_mels_lens_for_llm,
        "prompt_text_tokens_for_llm": data["prompt_text_tokens"],
        "text_tokens_for_llm": data["text_tokens"],
        "prompt_mels_for_flow_ori": torch.nn.utils.rnn.pad_sequence(data["mel"], batch_first=True, padding_value=0),
        "prompt_mels_lens_for_flow": torch.tensor(data['mel_len']),
        "spk_emb_for_flow": torch.tensor(data["spk_emb"]),
        "sampling_params": SamplingParams(use_ras=True, win_size=25, tau_r=0.2),
        "spk_ids": data["spks_list"],
        "infos": [data["info"]],
        "use_dialect_prompt": use_dialect,
    }
    
    if use_dialect:
        processed_data["dialect_prompt_text_tokens_for_llm"] = data["dialect_prompt_text_tokens"]
        processed_data["dialect_prefix"] = data["dialect_prefix"]
    
    # 推理
    results = model.forward_longform(**processed_data)
    
    # 拼接音频
    audio = None
    for wav in results['generated_wavs']:
        audio = wav if audio is None else torch.concat([audio, wav], axis=1)
    
    return 24000, audio.cpu().squeeze(0).numpy()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期"""
    load_model()
    yield
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# 创建FastAPI应用
app = FastAPI(
    title="SoulX-Podcast API",
    description="播客语音合成服务 - UI + API + MCP",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 确保目录存在
Path("api/temp").mkdir(parents=True, exist_ok=True)
Path("api/outputs").mkdir(parents=True, exist_ok=True)


# ==================== API 端点 ====================

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    gpu: dict


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health():
    """健康检查"""
    return HealthResponse(
        status="healthy",
        model_loaded=model is not None,
        gpu=get_gpu_status()
    )


@app.get("/api/gpu", tags=["GPU"])
async def gpu_status():
    """获取GPU状态"""
    return get_gpu_status()


@app.post("/api/gpu/offload", tags=["GPU"])
async def gpu_offload():
    """释放GPU显存（注意：此操作会清空缓存但不卸载模型）"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"status": "cache_cleared"}


@app.post("/api/generate", tags=["Generation"])
async def api_generate(
    prompt_audio: List[UploadFile] = File(..., description="参考音频(1-4个)"),
    prompt_texts: List[str] = Form(..., description="参考文本"),
    dialogue_text: str = Form(..., description="对话文本 [S1]xxx[S2]xxx"),
    dialect_prompts: Optional[List[str]] = Form(None, description="方言提示"),
    seed: int = Form(1988, description="随机种子"),
):
    """
    生成播客语音
    
    - prompt_audio: 参考音频文件列表
    - prompt_texts: 对应的参考文本
    - dialogue_text: 对话文本，格式 [S1]文本[S2]文本...
    - dialect_prompts: 可选的方言提示
    - seed: 随机种子
    """
    import uuid
    task_id = str(uuid.uuid4())[:8]
    
    try:
        # 保存上传文件
        audio_paths = []
        for i, f in enumerate(prompt_audio):
            path = Path(f"api/temp/{task_id}_{i}.wav")
            with open(path, "wb") as out:
                out.write(await f.read())
            audio_paths.append(str(path))
        
        # 生成
        sr, audio = generate_audio(
            audio_paths, prompt_texts, dialogue_text,
            dialect_prompts, seed
        )
        
        # 保存结果
        output_path = Path(f"api/outputs/{task_id}.wav")
        wavfile.write(str(output_path), sr, audio)
        
        # 清理临时文件
        for p in audio_paths:
            Path(p).unlink(missing_ok=True)
        
        return FileResponse(
            str(output_path),
            media_type="audio/wav",
            filename=f"{task_id}.wav"
        )
    
    except Exception as e:
        logger.error(f"Generation failed: {e}", exc_info=True)
        raise HTTPException(500, str(e))


@app.get("/download/{filename}", tags=["Download"])
async def download(filename: str):
    """下载生成的音频"""
    path = Path(f"api/outputs/{filename}")
    if not path.exists():
        raise HTTPException(404, "File not found")
    return FileResponse(str(path), media_type="audio/wav", filename=filename)


# ==================== UI 页面 ====================

def get_ui_html(lang: str = "zh-CN") -> str:
    """生成UI HTML"""
    t = I18N.get(lang, I18N["en"])
    
    return f'''<!DOCTYPE html>
<html lang="{lang}">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{t["title"]}</title>
    <style>
        :root {{
            --bg: #1a1a2e;
            --card: #16213e;
            --primary: #e94560;
            --text: #eee;
            --border: #0f3460;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: var(--bg);
            color: var(--text);
            min-height: 100vh;
            padding: 20px;
        }}
        .container {{ max-width: 1200px; margin: 0 auto; }}
        header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 20px;
            padding: 15px;
            background: var(--card);
            border-radius: 10px;
        }}
        h1 {{ font-size: 1.5rem; }}
        .lang-select {{
            padding: 8px 12px;
            background: var(--border);
            border: none;
            color: var(--text);
            border-radius: 5px;
            cursor: pointer;
        }}
        .grid {{
            display: grid;
            grid-template-columns: 1fr 1fr 2fr;
            gap: 20px;
        }}
        @media (max-width: 900px) {{
            .grid {{ grid-template-columns: 1fr; }}
        }}
        .card {{
            background: var(--card);
            border-radius: 10px;
            padding: 20px;
        }}
        .card h3 {{
            margin-bottom: 15px;
            color: var(--primary);
            font-size: 1rem;
        }}
        label {{
            display: block;
            margin-bottom: 5px;
            font-size: 0.9rem;
            color: #aaa;
        }}
        input[type="file"], input[type="text"], input[type="number"], textarea {{
            width: 100%;
            padding: 10px;
            margin-bottom: 15px;
            background: var(--bg);
            border: 1px solid var(--border);
            border-radius: 5px;
            color: var(--text);
            font-size: 0.9rem;
        }}
        textarea {{ min-height: 200px; resize: vertical; }}
        button {{
            width: 100%;
            padding: 12px;
            background: var(--primary);
            border: none;
            border-radius: 5px;
            color: white;
            font-size: 1rem;
            cursor: pointer;
            transition: opacity 0.2s;
        }}
        button:hover {{ opacity: 0.9; }}
        button:disabled {{ opacity: 0.5; cursor: not-allowed; }}
        .gpu-status {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 10px;
            background: var(--bg);
            border-radius: 5px;
            margin-bottom: 15px;
            font-size: 0.85rem;
        }}
        .gpu-status button {{
            width: auto;
            padding: 5px 10px;
            font-size: 0.8rem;
        }}
        #result {{ margin-top: 20px; }}
        audio {{ width: 100%; margin-top: 10px; }}
        .progress {{
            height: 4px;
            background: var(--border);
            border-radius: 2px;
            margin-top: 10px;
            overflow: hidden;
            display: none;
        }}
        .progress-bar {{
            height: 100%;
            background: var(--primary);
            width: 0%;
            animation: loading 2s infinite;
        }}
        @keyframes loading {{
            0% {{ width: 0%; }}
            50% {{ width: 70%; }}
            100% {{ width: 100%; }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>🎙️ {t["title"]}</h1>
            <select class="lang-select" onchange="changeLang(this.value)">
                <option value="zh-CN" {"selected" if lang=="zh-CN" else ""}>简体中文</option>
                <option value="zh-TW" {"selected" if lang=="zh-TW" else ""}>繁體中文</option>
                <option value="en" {"selected" if lang=="en" else ""}>English</option>
                <option value="ja" {"selected" if lang=="ja" else ""}>日本語</option>
            </select>
        </header>
        
        <div class="gpu-status">
            <span>{t["gpu_status"]}: <span id="gpu-info">Loading...</span></span>
            <button onclick="offloadGPU()">{t["offload"]}</button>
        </div>
        
        <form id="form" enctype="multipart/form-data">
            <div class="grid">
                <div class="card">
                    <h3>👤 Speaker 1</h3>
                    <label>{t["spk1_audio"]}</label>
                    <input type="file" name="prompt_audio" accept="audio/*" required>
                    <label>{t["spk1_text"]}</label>
                    <input type="text" name="prompt_texts" placeholder="参考音频对应的文本" required>
                    <label>{t["spk1_dialect"]}</label>
                    <input type="text" name="dialect_prompts" placeholder="可选: <|Sichuan|>方言文本">
                </div>
                
                <div class="card">
                    <h3>👤 Speaker 2</h3>
                    <label>{t["spk2_audio"]}</label>
                    <input type="file" name="prompt_audio" accept="audio/*" required>
                    <label>{t["spk2_text"]}</label>
                    <input type="text" name="prompt_texts" placeholder="参考音频对应的文本" required>
                    <label>{t["spk2_dialect"]}</label>
                    <input type="text" name="dialect_prompts" placeholder="可选: <|Sichuan|>方言文本">
                </div>
                
                <div class="card">
                    <h3>📝 {t["dialogue"]}</h3>
                    <label>{t["dialogue_hint"]}</label>
                    <textarea name="dialogue_text" placeholder="[S1] 你好，欢迎收听我们的播客！&#10;[S2] 大家好，今天我们来聊聊AI技术。&#10;[S1] 是的，AI发展真的很快！" required></textarea>
                    
                    <div style="display:flex;gap:10px;margin-bottom:15px;">
                        <div style="flex:1">
                            <label>{t["seed"]}</label>
                            <input type="number" name="seed" value="1988">
                        </div>
                    </div>
                    
                    <button type="submit" id="submit-btn">{t["generate"]}</button>
                    <div class="progress" id="progress">
                        <div class="progress-bar"></div>
                    </div>
                </div>
            </div>
        </form>
        
        <div id="result" class="card" style="display:none;">
            <h3>🎵 {t["result"]}</h3>
            <audio id="audio" controls></audio>
            <a id="download" style="display:block;margin-top:10px;color:var(--primary);">Download</a>
        </div>
    </div>
    
    <script>
        function changeLang(lang) {{
            window.location.href = '/?lang=' + lang;
        }}
        
        async function updateGPU() {{
            try {{
                const res = await fetch('/api/gpu');
                const data = await res.json();
                document.getElementById('gpu-info').textContent = 
                    data.available ? data.memory_allocated + ' / ' + data.device : 'N/A';
            }} catch(e) {{
                document.getElementById('gpu-info').textContent = 'Error';
            }}
        }}
        
        async function offloadGPU() {{
            await fetch('/api/gpu/offload', {{method: 'POST'}});
            updateGPU();
        }}
        
        document.getElementById('form').onsubmit = async (e) => {{
            e.preventDefault();
            const btn = document.getElementById('submit-btn');
            const progress = document.getElementById('progress');
            const result = document.getElementById('result');
            
            btn.disabled = true;
            btn.textContent = '{t["processing"]}';
            progress.style.display = 'block';
            result.style.display = 'none';
            
            try {{
                const formData = new FormData(e.target);
                const res = await fetch('/api/generate', {{
                    method: 'POST',
                    body: formData
                }});
                
                if (!res.ok) throw new Error(await res.text());
                
                const blob = await res.blob();
                const url = URL.createObjectURL(blob);
                
                document.getElementById('audio').src = url;
                document.getElementById('download').href = url;
                document.getElementById('download').download = 'podcast.wav';
                result.style.display = 'block';
            }} catch(err) {{
                alert('Error: ' + err.message);
            }} finally {{
                btn.disabled = false;
                btn.textContent = '{t["generate"]}';
                progress.style.display = 'none';
                updateGPU();
            }}
        }};
        
        updateGPU();
        setInterval(updateGPU, 30000);
    </script>
</body>
</html>'''


@app.get("/", response_class=HTMLResponse, tags=["UI"])
async def ui(request: Request, lang: str = "zh-CN"):
    """Web UI 界面"""
    return get_ui_html(lang)


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
