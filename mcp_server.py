"""
SoulX-Podcast MCP Server
Model Context Protocol 接口
"""
import os
import re
import uuid
import logging
from pathlib import Path
from typing import List, Optional

import torch
import numpy as np
import random
import s3tokenizer
import scipy.io.wavfile as wavfile
from fastmcp import FastMCP

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 全局模型
model = None
dataset = None
config = None


def ensure_model():
    """确保模型已加载"""
    global model, dataset, config
    
    if model is not None:
        return
    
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
    logger.info("Model loaded!")


# 创建MCP服务器
mcp = FastMCP("soulx-podcast")


@mcp.tool()
def generate_podcast(
    prompt_audio_paths: List[str],
    prompt_texts: List[str],
    dialogue_text: str,
    dialect_prompts: Optional[List[str]] = None,
    seed: int = 1988,
    output_path: Optional[str] = None,
) -> dict:
    """
    生成播客语音
    
    Args:
        prompt_audio_paths: 参考音频文件路径列表（1-4个说话人）
        prompt_texts: 对应的参考文本列表
        dialogue_text: 对话文本，格式为 [S1]文本[S2]文本...
        dialect_prompts: 可选的方言提示列表，如 ["<|Sichuan|>方言文本", ""]
        seed: 随机种子
        output_path: 输出文件路径，默认自动生成
    
    Returns:
        dict: 包含 status, output_path, duration 等信息
    
    Example:
        generate_podcast(
            prompt_audio_paths=["speaker1.wav", "speaker2.wav"],
            prompt_texts=["说话人1的参考文本", "说话人2的参考文本"],
            dialogue_text="[S1]你好！[S2]你好，很高兴见到你！",
            seed=1988
        )
    """
    try:
        ensure_model()
        from soulxpodcast.config import SamplingParams
        
        # 验证输入
        if len(prompt_audio_paths) != len(prompt_texts):
            return {"status": "error", "error": "音频和文本数量不匹配"}
        
        for p in prompt_audio_paths:
            if not Path(p).exists():
                return {"status": "error", "error": f"文件不存在: {p}"}
        
        # 设置随机种子
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        
        # 解析对话
        target_text_list = re.findall(r"(\[S[0-9]\][^\[\]]*)", dialogue_text)
        target_text_list = [t.strip() for t in target_text_list if t.strip()]
        
        if not target_text_list:
            return {"status": "error", "error": "对话文本格式错误"}
        
        spks, texts = [], []
        for target_text in target_text_list:
            match = re.match(r'(\[S[1-9]\])(.+)', target_text)
            if match:
                spks.append(int(match.group(1)[2]) - 1)
                texts.append(match.group(2))
        
        # 构建数据
        dataitem = {
            "key": "mcp_001",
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
        
        audio_np = audio.cpu().squeeze(0).numpy()
        duration = len(audio_np) / 24000
        
        # 保存
        if output_path is None:
            Path("outputs").mkdir(exist_ok=True)
            output_path = f"outputs/podcast_{uuid.uuid4().hex[:8]}.wav"
        
        wavfile.write(output_path, 24000, audio_np)
        
        return {
            "status": "success",
            "output_path": str(Path(output_path).absolute()),
            "duration": f"{duration:.2f}s",
            "sample_rate": 24000,
        }
        
    except Exception as e:
        logger.error(f"Generation failed: {e}", exc_info=True)
        return {"status": "error", "error": str(e)}


@mcp.tool()
def get_gpu_status() -> dict:
    """
    获取GPU状态信息
    
    Returns:
        dict: GPU可用性、设备名称、显存使用情况
    """
    if not torch.cuda.is_available():
        return {"available": False}
    
    return {
        "available": True,
        "device": torch.cuda.get_device_name(0),
        "memory_allocated_gb": round(torch.cuda.memory_allocated() / 1024**3, 2),
        "memory_reserved_gb": round(torch.cuda.memory_reserved() / 1024**3, 2),
        "model_loaded": model is not None,
    }


@mcp.tool()
def clear_gpu_cache() -> dict:
    """
    清理GPU缓存（不卸载模型）
    
    Returns:
        dict: 操作状态
    """
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        return {"status": "success", "message": "GPU cache cleared"}
    return {"status": "skipped", "message": "No GPU available"}


@mcp.tool()
def list_example_audios() -> dict:
    """
    列出示例音频文件
    
    Returns:
        dict: 可用的示例音频路径
    """
    example_dir = Path("example/audios")
    if not example_dir.exists():
        return {"status": "error", "error": "Example directory not found"}
    
    audios = list(example_dir.glob("*.wav"))
    return {
        "status": "success",
        "audios": [str(a.absolute()) for a in audios],
    }


@mcp.tool()
def get_dialect_examples() -> dict:
    """
    获取方言提示示例
    
    Returns:
        dict: 各方言的提示文本示例
    """
    return {
        "status": "success",
        "dialects": {
            "sichuan": {
                "prefix": "<|Sichuan|>",
                "example": "<|Sichuan|>走嘛，切吃那家新开的麻辣烫，听别个说味道硬是霸道得很！"
            },
            "yue": {
                "prefix": "<|Yue|>",
                "example": "<|Yue|>喂，你今日得唔得闲啊？一齐去饮茶啦！"
            },
            "henan": {
                "prefix": "<|Henan|>",
                "example": "<|Henan|>俺跟你说，这事儿可得劲儿哩很！"
            }
        },
        "paralinguistic_tags": [
            "<|laughter|>",
            "<|sigh|>",
            "<|breathing|>",
            "<|coughing|>",
            "<|throat_clearing|>"
        ]
    }


if __name__ == "__main__":
    mcp.run()
