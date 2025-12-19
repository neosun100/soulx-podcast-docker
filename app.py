"""
SoulX-Podcast 统一服务入口
UI + API + MCP 三合一
"""
import os
import re
import logging
from pathlib import Path
from typing import List, Optional
from contextlib import asynccontextmanager

import torch
import numpy as np
import random
import s3tokenizer
import scipy.io.wavfile as wavfile
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

model = None
dataset = None
config = None

I18N = {
    "zh-CN": {
        "title": "SoulX-Podcast 播客语音合成",
        "spk_audio": "参考音频",
        "spk_text": "参考文本",
        "spk_dialect": "方言提示",
        "dialogue": "合成文本",
        "generate": "生成语音",
        "seed": "随机种子",
        "gpu_status": "GPU状态",
        "offload": "释放缓存",
        "result": "生成结果",
        "processing": "处理中...",
        "tips": "💡 提示",
        "tips_content": "• 单人TTS: 只上传Speaker 1，文本用 [S1]<br>• 多人对话: 上传多个Speaker，文本用 [S1][S2]...<br>• 副语言标签: &lt;|laughter|&gt; &lt;|sigh|&gt; &lt;|breathing|&gt;<br>• 方言前缀: &lt;|Sichuan|&gt; &lt;|Yue|&gt; &lt;|Henan|&gt;",
    },
    "en": {
        "title": "SoulX-Podcast Speech Synthesis",
        "spk_audio": "Reference Audio",
        "spk_text": "Reference Text",
        "spk_dialect": "Dialect Prompt",
        "dialogue": "Synthesis Text",
        "generate": "Generate",
        "seed": "Seed",
        "gpu_status": "GPU Status",
        "offload": "Clear Cache",
        "result": "Result",
        "processing": "Processing...",
        "tips": "💡 Tips",
        "tips_content": "• Monologue TTS: Upload Speaker 1 only, use [S1]<br>• Multi-speaker: Upload multiple speakers, use [S1][S2]...<br>• Paralinguistic: &lt;|laughter|&gt; &lt;|sigh|&gt; &lt;|breathing|&gt;<br>• Dialect prefix: &lt;|Sichuan|&gt; &lt;|Yue|&gt; &lt;|Henan|&gt;",
    },
    "zh-TW": {
        "title": "SoulX-Podcast 播客語音合成",
        "spk_audio": "參考音頻",
        "spk_text": "參考文本",
        "spk_dialect": "方言提示",
        "dialogue": "合成文本",
        "generate": "生成語音",
        "seed": "隨機種子",
        "gpu_status": "GPU狀態",
        "offload": "釋放緩存",
        "result": "生成結果",
        "processing": "處理中...",
        "tips": "💡 提示",
        "tips_content": "• 單人TTS: 只上傳Speaker 1，文本用 [S1]<br>• 多人對話: 上傳多個Speaker，文本用 [S1][S2]...<br>• 副語言標籤: &lt;|laughter|&gt; &lt;|sigh|&gt;<br>• 方言前綴: &lt;|Sichuan|&gt; &lt;|Yue|&gt; &lt;|Henan|&gt;",
    },
    "ja": {
        "title": "SoulX-Podcast 音声合成",
        "spk_audio": "参照音声",
        "spk_text": "参照テキスト",
        "spk_dialect": "方言プロンプト",
        "dialogue": "合成テキスト",
        "generate": "生成",
        "seed": "シード",
        "gpu_status": "GPU状態",
        "offload": "キャッシュクリア",
        "result": "結果",
        "processing": "処理中...",
        "tips": "💡 ヒント",
        "tips_content": "• 単独TTS: Speaker 1のみ、[S1]を使用<br>• 複数話者: 複数アップロード、[S1][S2]...<br>• 副言語: &lt;|laughter|&gt; &lt;|sigh|&gt;<br>• 方言: &lt;|Sichuan|&gt; &lt;|Yue|&gt; &lt;|Henan|&gt;",
    },
}


def load_model():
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
    
    config = Config(model=model_path, enforce_eager=True, llm_engine=llm_engine, hf_config=hf_config)
    model = SoulXPodcast(config)
    dataset = PodcastInferHandler(model.llm.tokenizer, None, config)
    logger.info("Model loaded!")


def get_gpu_status():
    if not torch.cuda.is_available():
        return {"available": False}
    return {
        "available": True,
        "device": torch.cuda.get_device_name(0),
        "memory_allocated": f"{torch.cuda.memory_allocated() / 1024**3:.2f} GB",
        "memory_reserved": f"{torch.cuda.memory_reserved() / 1024**3:.2f} GB",
    }


def generate_audio(prompt_audio_paths, prompt_texts, dialogue_text, dialect_prompts=None, seed=1988):
    global model, dataset
    from soulxpodcast.config import SamplingParams
    
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    
    target_text_list = re.findall(r"(\[S[0-9]\][^\[\]]*)", dialogue_text)
    target_text_list = [t.strip() for t in target_text_list if t.strip()]
    
    spks, texts = [], []
    for target_text in target_text_list:
        match = re.match(r'(\[S[1-9]\])(.+)', target_text)
        if match:
            spks.append(int(match.group(1)[2]) - 1)
            texts.append(match.group(2))
    
    dataitem = {"key": "001", "prompt_text": prompt_texts, "prompt_wav": prompt_audio_paths, "text": texts, "spk": spks}
    
    use_dialect = dialect_prompts and any(d.strip() for d in dialect_prompts)
    if use_dialect:
        dataitem["dialect_prompt_text"] = dialect_prompts
    
    dataset.update_datasource([dataitem])
    data = dataset[0]
    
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
    
    results = model.forward_longform(**processed_data)
    
    audio = None
    for wav in results['generated_wavs']:
        audio = wav if audio is None else torch.concat([audio, wav], axis=1)
    
    return 24000, audio.cpu().squeeze(0).numpy()


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


app = FastAPI(title="SoulX-Podcast API", version="1.0.0", lifespan=lifespan, docs_url="/docs")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

Path("api/temp").mkdir(parents=True, exist_ok=True)
Path("api/outputs").mkdir(parents=True, exist_ok=True)


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    gpu: dict


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health():
    """健康检查"""
    return HealthResponse(status="healthy", model_loaded=model is not None, gpu=get_gpu_status())


@app.get("/api/gpu", tags=["GPU"])
async def gpu_status():
    """获取GPU状态"""
    return get_gpu_status()


@app.post("/api/gpu/offload", tags=["GPU"])
async def gpu_offload():
    """清理GPU缓存"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"status": "cache_cleared"}


@app.post("/api/generate", tags=["Generation"])
async def api_generate(
    prompt_audio: List[UploadFile] = File(..., description="参考音频(1-4个)"),
    prompt_texts: List[str] = Form(..., description="参考文本"),
    dialogue_text: str = Form(..., description="合成文本 [S1]xxx 或 [S1]xxx[S2]xxx"),
    dialect_prompts: Optional[List[str]] = Form(None, description="方言提示 <|Sichuan|>/<|Yue|>/<|Henan|>"),
    seed: int = Form(1988, description="随机种子"),
):
    """
    生成播客语音
    
    支持功能:
    - 单人TTS: 上传1个音频，文本用[S1]
    - 多人对话: 上传多个音频，文本用[S1][S2]...
    - 方言: dialect_prompts使用 <|Sichuan|>/<|Yue|>/<|Henan|> 前缀
    - 副语言: 文本中可用 <|laughter|> <|sigh|> <|breathing|> <|coughing|>
    """
    import uuid
    task_id = str(uuid.uuid4())[:8]
    
    try:
        audio_paths = []
        for i, f in enumerate(prompt_audio):
            path = Path(f"api/temp/{task_id}_{i}.wav")
            with open(path, "wb") as out:
                out.write(await f.read())
            audio_paths.append(str(path))
        
        sr, audio = generate_audio(audio_paths, prompt_texts, dialogue_text, dialect_prompts, seed)
        
        output_path = Path(f"api/outputs/{task_id}.wav")
        wavfile.write(str(output_path), sr, audio)
        
        for p in audio_paths:
            Path(p).unlink(missing_ok=True)
        
        return FileResponse(str(output_path), media_type="audio/wav", filename=f"{task_id}.wav")
    except Exception as e:
        logger.error(f"Generation failed: {e}", exc_info=True)
        raise HTTPException(500, str(e))


@app.get("/download/{filename}", tags=["Download"])
async def download(filename: str):
    """下载音频"""
    path = Path(f"api/outputs/{filename}")
    if not path.exists():
        raise HTTPException(404, "File not found")
    return FileResponse(str(path), media_type="audio/wav", filename=filename)


def get_ui_html(lang: str = "zh-CN") -> str:
    t = I18N.get(lang, I18N["en"])
    return f'''<!DOCTYPE html>
<html lang="{lang}">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{t["title"]}</title>
    <style>
        :root {{ --bg: #1a1a2e; --card: #16213e; --primary: #e94560; --text: #eee; --border: #0f3460; --tip: #2d4a3e; }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: var(--bg); color: var(--text); min-height: 100vh; padding: 20px; }}
        .container {{ max-width: 1200px; margin: 0 auto; }}
        header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 15px; padding: 15px; background: var(--card); border-radius: 10px; }}
        h1 {{ font-size: 1.4rem; }}
        .lang-select {{ padding: 8px 12px; background: var(--border); border: none; color: var(--text); border-radius: 5px; cursor: pointer; }}
        .tips {{ background: var(--tip); padding: 12px 15px; border-radius: 8px; margin-bottom: 15px; font-size: 0.85rem; line-height: 1.6; }}
        .tips strong {{ color: #7bed9f; }}
        .grid {{ display: grid; grid-template-columns: 1fr 1fr 2fr; gap: 15px; }}
        @media (max-width: 900px) {{ .grid {{ grid-template-columns: 1fr; }} }}
        .card {{ background: var(--card); border-radius: 10px; padding: 15px; }}
        .card h3 {{ margin-bottom: 12px; color: var(--primary); font-size: 0.95rem; }}
        label {{ display: block; margin-bottom: 4px; font-size: 0.85rem; color: #aaa; }}
        input[type="file"], input[type="text"], input[type="number"], textarea {{ width: 100%; padding: 8px; margin-bottom: 12px; background: var(--bg); border: 1px solid var(--border); border-radius: 5px; color: var(--text); font-size: 0.85rem; }}
        textarea {{ min-height: 180px; resize: vertical; }}
        button {{ width: 100%; padding: 10px; background: var(--primary); border: none; border-radius: 5px; color: white; font-size: 0.95rem; cursor: pointer; }}
        button:hover {{ opacity: 0.9; }}
        button:disabled {{ opacity: 0.5; cursor: not-allowed; }}
        .gpu-status {{ display: flex; justify-content: space-between; align-items: center; padding: 8px 12px; background: var(--bg); border-radius: 5px; margin-bottom: 12px; font-size: 0.8rem; }}
        .gpu-status button {{ width: auto; padding: 4px 10px; font-size: 0.75rem; }}
        #result {{ margin-top: 15px; }}
        audio {{ width: 100%; margin-top: 8px; }}
        .progress {{ height: 3px; background: var(--border); border-radius: 2px; margin-top: 8px; overflow: hidden; display: none; }}
        .progress-bar {{ height: 100%; background: var(--primary); animation: loading 2s infinite; }}
        @keyframes loading {{ 0% {{ width: 0%; }} 50% {{ width: 70%; }} 100% {{ width: 100%; }} }}
        .optional {{ color: #666; font-size: 0.75rem; }}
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
        
        <div class="tips"><strong>{t["tips"]}</strong><br>{t["tips_content"]}</div>
        
        <div class="gpu-status">
            <span>{t["gpu_status"]}: <span id="gpu-info">Loading...</span></span>
            <button onclick="offloadGPU()">{t["offload"]}</button>
        </div>
        
        <form id="form" enctype="multipart/form-data">
            <div class="grid">
                <div class="card">
                    <h3>👤 Speaker 1 <span style="color:#7bed9f">(必需)</span></h3>
                    <label>{t["spk_audio"]}</label>
                    <input type="file" name="prompt_audio" accept="audio/*" required>
                    <label>{t["spk_text"]}</label>
                    <input type="text" name="prompt_texts" placeholder="参考音频对应的文本内容" required>
                    <label>{t["spk_dialect"]} <span class="optional">(可选)</span></label>
                    <input type="text" name="dialect_prompts" placeholder="<|Sichuan|>方言示例文本">
                </div>
                
                <div class="card">
                    <h3>👤 Speaker 2 <span class="optional">(可选)</span></h3>
                    <label>{t["spk_audio"]}</label>
                    <input type="file" name="prompt_audio" accept="audio/*">
                    <label>{t["spk_text"]}</label>
                    <input type="text" name="prompt_texts" placeholder="多人对话时填写">
                    <label>{t["spk_dialect"]} <span class="optional">(可选)</span></label>
                    <input type="text" name="dialect_prompts" placeholder="<|Yue|>方言示例文本">
                </div>
                
                <div class="card">
                    <h3>📝 {t["dialogue"]}</h3>
                    <textarea name="dialogue_text" placeholder="[S1] 你好，欢迎收听我们的播客！&#10;[S2] 大家好，今天我们来聊聊AI技术。&#10;[S1] 是的，<|laughter|> AI发展真的很快！&#10;&#10;单人TTS示例:&#10;[S1] 这是一段单人语音合成的示例文本。" required></textarea>
                    <div style="display:flex;gap:10px;margin-bottom:12px;">
                        <div style="flex:1">
                            <label>{t["seed"]}</label>
                            <input type="number" name="seed" value="1988">
                        </div>
                    </div>
                    <button type="submit" id="submit-btn">{t["generate"]}</button>
                    <div class="progress" id="progress"><div class="progress-bar"></div></div>
                </div>
            </div>
        </form>
        
        <div id="result" class="card" style="display:none;">
            <h3>🎵 {t["result"]}</h3>
            <audio id="audio" controls></audio>
            <a id="download" style="display:block;margin-top:8px;color:var(--primary);">Download</a>
        </div>
    </div>
    
    <script>
        function changeLang(lang) {{ window.location.href = '/?lang=' + lang; }}
        
        async function updateGPU() {{
            try {{
                const res = await fetch('/api/gpu');
                const data = await res.json();
                document.getElementById('gpu-info').textContent = data.available ? data.memory_allocated + ' / ' + data.device : 'N/A';
            }} catch(e) {{ document.getElementById('gpu-info').textContent = 'Error'; }}
        }}
        
        async function offloadGPU() {{ await fetch('/api/gpu/offload', {{method: 'POST'}}); updateGPU(); }}
        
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
                // 过滤空的可选字段
                const newFormData = new FormData();
                const audioFiles = formData.getAll('prompt_audio').filter(f => f.size > 0);
                const texts = formData.getAll('prompt_texts').filter((t, i) => i < audioFiles.length && t.trim());
                const dialects = formData.getAll('dialect_prompts').filter((t, i) => i < audioFiles.length);
                
                audioFiles.forEach(f => newFormData.append('prompt_audio', f));
                texts.forEach(t => newFormData.append('prompt_texts', t));
                dialects.forEach(t => newFormData.append('dialect_prompts', t));
                newFormData.append('dialogue_text', formData.get('dialogue_text'));
                newFormData.append('seed', formData.get('seed'));
                
                const res = await fetch('/api/generate', {{ method: 'POST', body: newFormData }});
                if (!res.ok) throw new Error(await res.text());
                
                const blob = await res.blob();
                const url = URL.createObjectURL(blob);
                document.getElementById('audio').src = url;
                document.getElementById('download').href = url;
                document.getElementById('download').download = 'podcast.wav';
                result.style.display = 'block';
            }} catch(err) {{ alert('Error: ' + err.message); }}
            finally {{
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
    """Web UI"""
    return get_ui_html(lang)


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
