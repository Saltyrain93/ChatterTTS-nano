# File: engine.py
# Core TTS model loading and speech generation logic
# FINAL OPTIMIZED VERSION with torch.compile() for Original Chatterbox

import os
import logging
import random
import numpy as np
import torch
import torchaudio
import gc
import tempfile
import re
from typing import Any, Dict, List, Optional, Tuple
from pathlib import Path
import sys 


# ===============================================================
# GPU PERFORMANCE SETTINGS (ÉP XUNG CHO RTX 4070)
# ===============================================================
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('medium')
    device_name = torch.cuda.get_device_name(0)
    print(f"[GPU INFO] Using device: {device_name} (Optimized with TF32 & cuDNN)")

# Các import cần thiết từ thư viện gốc và các module của bạn
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from chatterbox.tts import ChatterboxTTS
import whisper
import difflib
from concurrent.futures import ThreadPoolExecutor, as_completed
import utils
from config import config_manager

logger = logging.getLogger(__name__)

from safetensors.torch import load_file as load_safetensors
from chatterbox.models.t3 import T3
from chatterbox.models.t3.modules.t3_config import T3Config
from chatterbox.models.s3gen import S3Gen
from chatterbox.models.voice_encoder import VoiceEncoder
from chatterbox.models.tokenizers import MTLTokenizer
from chatterbox.mtl_tts import Conditionals

# ===============================================================
# LỚP VÁ LỖI CỦA BẠN (GIỮ NGUYÊN BẢN)
# ===============================================================
class PatchedChatterboxTTS(ChatterboxMultilingualTTS):
    @classmethod
    def from_local(cls, ckpt_dir, device) -> 'PatchedChatterboxTTS':
        print("🚀 Using PatchedChatterboxTTS.from_local to load the model.")
        ckpt_dir = Path(ckpt_dir)

        ve = VoiceEncoder()
        ve.load_state_dict(torch.load(ckpt_dir / "ve.pt", map_location="cpu", weights_only=True))
        ve.to(device).eval()
        
        from chatterbox.models.t3.llama_configs import LLAMA_CONFIGS
        from transformers import LlamaConfig, LlamaModel
        
        class PatchedT3(T3):
            def __init__(self, hp=None):
                super().__init__(hp)
                cfg = self.cfg
                cfg._attn_implementation = "eager"
                self.tfmr = LlamaModel(cfg)

        t3 = PatchedT3(T3Config.multilingual()) 
        
        t3_state = load_safetensors(ckpt_dir / "t3_23lang.safetensors")
        if "model" in t3_state.keys():
            t3_state = t3_state["model"][0]
        t3.load_state_dict(t3_state)
        t3.to(device).eval()

        s3gen = S3Gen()
        s3gen.load_state_dict(torch.load(ckpt_dir / "s3gen.pt", map_location="cpu", weights_only=True))
        s3gen.to(device).eval()

        tokenizer = MTLTokenizer(str(ckpt_dir / "mtl_tokenizer.json"))

        conds = None
        if (builtin_voice := ckpt_dir / "conds.pt").exists():
            conds = Conditionals.load(builtin_voice).to(device)

        return cls(t3, s3gen, ve, tokenizer, device, conds=conds)

# ===============================================================
# GLOBAL VARIABLES
# ===============================================================
multilingual_model: Optional[PatchedChatterboxTTS] = None
MULTILINGUAL_MODEL_LOADED: bool = False
chatterbox_model: Optional[ChatterboxTTS] = None
MODEL_LOADED: bool = False
model_device: str = "cuda" if torch.cuda.is_available() else "cpu"

# ===============================================================
# HELPER FUNCTIONS (Thêm lại để GUI không bị lỗi)
# ===============================================================
def get_predefined_voices() -> List[Dict[str, str]]:
    return utils.get_predefined_voices()

def get_valid_reference_files() -> List[str]:
    return utils.get_valid_reference_files()

def set_seed(seed_value: int):
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
    random.seed(seed_value)
    np.random.seed(seed_value)
    logger.info(f"Global seed set to: {seed_value}")

# ===============================================================
# HÀM TẢI MÔ HÌNH (THÊM BƯỚC BIÊN DỊCH TẠI ĐÂY)
# ===============================================================
def load_model() -> bool:
    global chatterbox_model, MODEL_LOADED, model_device
    if MODEL_LOADED: return True

    try:
        model_repo_id = config_manager.get_string("model.repo_id", "ResembleAI/chatterbox")
        is_nano = "nano" in model_repo_id.lower()
        is_turbo = "turbo" in model_repo_id.lower()
        
        if is_nano or is_turbo:
            logger.info(f"Đang tải mô hình Chatterbox {model_repo_id} trên {model_device}...")
            try:
                from chatterbox.tts_turbo import ChatterboxTurboTTS
                from chatterbox.models.t3.llama_configs import LLAMA_CONFIGS
                
                # Monkey-patch to bypass hardcoded GPT2_medium in current chatterbox-tts version
                if is_nano:
                    LLAMA_CONFIGS["GPT2_medium"]["n_embd"] = 768
                    LLAMA_CONFIGS["GPT2_medium"]["hidden_size"] = 768
                    LLAMA_CONFIGS["GPT2_medium"]["n_head"] = 12
                    LLAMA_CONFIGS["GPT2_medium"]["n_layer"] = 12
                else:
                    LLAMA_CONFIGS["GPT2_medium"]["n_embd"] = 1024
                    LLAMA_CONFIGS["GPT2_medium"]["hidden_size"] = 1024
                    LLAMA_CONFIGS["GPT2_medium"]["n_head"] = 16
                    LLAMA_CONFIGS["GPT2_medium"]["n_layer"] = 24
                    
            except ImportError:
                logger.error("Vui lòng cập nhật chatterbox-tts (pip install --upgrade chatterbox-tts) để dùng mô hình Nano/Turbo.")
                return False
                
            model_cache_path = config_manager.get_string("paths.model_cache", "./model_cache")
            chatterbox_model = ChatterboxTurboTTS.from_local(model_cache_path, device=model_device)
        else:
            logger.info(f"Đang tải mô hình Chatterbox cơ bản trên {model_device}...")
            # For the base model, we'll continue using from_pretrained as before, which natively supports device
            chatterbox_model = ChatterboxTTS.from_pretrained(device=model_device)

        # ----------------------------------------------------------------------
        # TĂNG TỐC VỚI TORCH.COMPILE (BỎ QUA CHO BẢN NANO ĐỂ TRÁNH LỖI LNK1104 TRÊN WINDOWS)
        # ----------------------------------------------------------------------
        logger.info(">>> torch.compile() is disabled in Nano version for maximum stability on Windows.")

        MODEL_LOADED = True
        return True
    except Exception as e:
        logger.error(f"Lỗi tải mô hình: {e}", exc_info=True)
        return False


def load_multilingual_model() -> bool:
    global multilingual_model, MULTILINGUAL_MODEL_LOADED, model_device
    global chatterbox_model, MODEL_LOADED

    if MULTILINGUAL_MODEL_LOADED: return True

    if chatterbox_model is not None:
        chatterbox_model = None
        MODEL_LOADED = False
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        import gc
        gc.collect()

    try:
        logger.info(f"Đang tải PatchedChatterboxTTS trên {model_device}...")
        multilingual_model = PatchedChatterboxTTS.from_local("models", device=model_device) # Nhớ trỏ đúng đường dẫn thư mục models của bạn
        chatterbox_model = multilingual_model
        
        # ----------------------------------------------------------------------
        # TĂNG TỐC CHO MÔ HÌNH MULTILINGUAL
        # ----------------------------------------------------------------------
        if torch.cuda.is_available():
            try:
                logger.info(">>> Bật torch.compile() cho mô hình đa ngôn ngữ...")
                chatterbox_model.generate = torch.compile(
                    chatterbox_model.generate,
                    mode="reduce-overhead",
                    fullgraph=False
                )
                logger.info(">>> ✅ Sẵn sàng biên dịch!")
            except Exception as compile_err:
                 logger.error(f"Lỗi compile: {compile_err}")
        
        MULTILINGUAL_MODEL_LOADED = True
        MODEL_LOADED = True 
        return True
    except Exception as e:
        logger.error(f"Lỗi tải mô hình đa ngôn ngữ: {e}", exc_info=True)
        return False

# ===============================================================
# HÀM TỔNG HỢP (ÁP DỤNG KỸ THUẬT TĂNG TỐC TẠI ĐÂY)
# ===============================================================
def synthesize(
    text: str,
    audio_prompt_path: Optional[str] = None,
    temperature: float = 0.8,
    exaggeration: float = 0.5,
    cfg_weight: float = 0.5,
    seed: int = 0,
    language: str = "en",
) -> Tuple[Optional[torch.Tensor], Optional[int]]:
    
    global chatterbox_model
    if not MODEL_LOADED or chatterbox_model is None:
        return None, None
    
    try:
        if seed != 0: set_seed(seed)

        # Bắt buộc dùng bfloat16 cho RTX 4070
        dtype_to_use = torch.bfloat16 
        is_multilingual = isinstance(chatterbox_model, ChatterboxMultilingualTTS)

        # Bật cấu hình SDPA (Flash Attention) của PyTorch
        with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=True, enable_mem_efficient=True):
            # Lưu ý đổi torch.cuda.amp.autocast thành torch.autocast để không bị cảnh báo
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=dtype_to_use):
                
                # ... (Giữ nguyên đoạn code gọi chatterbox_model.generate của bạn ở đây) ...
                if is_multilingual:
                    wav_tensor = chatterbox_model.generate(
                        text=text,
                        audio_prompt_path=audio_prompt_path,
                        temperature=temperature,
                        exaggeration=exaggeration,
                        cfg_weight=cfg_weight,
                        language_id=language,
                    )
                else:
                    wav_tensor = chatterbox_model.generate(
                        text=text,
                        audio_prompt_path=audio_prompt_path,
                        temperature=temperature,
                        exaggeration=exaggeration,
                        cfg_weight=cfg_weight,
                    )

        return wav_tensor, chatterbox_model.sr

    except Exception as e:
        logger.error(f"Error during TTS synthesis: {e}", exc_info=True)
        return None, None

# ===============================================================
# CÁC HÀM WHISPER & CHUNK CỦA BẠN (GIỮ NGUYÊN KHÔNG ĐỔI)
# ===============================================================
def whisper_check(candidate_path: str, target_text: str, whisper_model) -> Tuple[float, str]:
    try:
        result = whisper_model.transcribe(candidate_path)
        transcribed = result['text'].strip().lower()
        score = difflib.SequenceMatcher(
            None,
            re.sub(r'[\W_]+', '', transcribed),
            re.sub(r'[\W_]+', '', target_text.strip().lower())
        ).ratio()
        return (score, transcribed)
    except Exception as e:
        return (0.0, f"ERROR: {e}")

def _process_one_chunk(text_chunk: str, chunk_idx: int, audio_prompt_path: str, params: dict, num_candidates: int, max_attempts: int) -> List[Dict[str, Any]]:
    candidates = []
    base_seed = params.get('seed', 0)
    for cand_idx in range(num_candidates):
        for attempt in range(max_attempts):
            current_seed = base_seed + chunk_idx * 1000 + cand_idx * 100 + attempt if base_seed != 0 else random.randint(1, 2**32 - 1)
            try:
                wav_tensor, sr = synthesize(
                    text=text_chunk, audio_prompt_path=audio_prompt_path,
                    temperature=params['temperature'], exaggeration=params['exaggeration'],
                    cfg_weight=params['cfg_weight'], seed=current_seed, language=params.get('language', 'en')
                )
                if wav_tensor is None: continue
                temp_dir = tempfile.gettempdir()
                candidate_path = os.path.join(temp_dir, f"chunk{chunk_idx}_cand{cand_idx}_att{attempt}.wav")
                utils.save_audio_tensor_to_file(wav_tensor, sr, candidate_path)
                candidates.append({'path': candidate_path, 'text': text_chunk, 'seed': current_seed})
                break 
            except Exception as e:
                logger.error(f"Chunk {chunk_idx}, Cand {cand_idx}, Attempt {attempt} failed: {e}")
    return candidates

def synthesize_with_validation(full_text: str, audio_prompt_path: str, params: dict, options: dict, progress_callback=None) -> Tuple[Optional[torch.Tensor], int]:
    global chatterbox_model
    if not MODEL_LOADED: return None, 0

    num_candidates = options.get('num_candidates', 3)
    bypass_whisper_check = options.get('bypass_whisper_check', False)
    whisper_model_name = options.get('whisper_model', 'base')
    num_parallel_workers = options.get('parallel_workers', 1) 

    text_chunks = utils.split_into_sentences(full_text)
    final_waveforms = []

    if bypass_whisper_check:
        for idx, chunk in enumerate(text_chunks):
            candidates = _process_one_chunk(chunk, idx, audio_prompt_path, params, num_candidates=1, max_attempts=1)
            if candidates:
                wav, _ = torchaudio.load(candidates[0]['path'])
                final_waveforms.append(wav)
            if progress_callback: progress_callback(f"Đang xử lý câu {idx+1}/{len(text_chunks)}")
    else:
        try:
            whisper_model = whisper.load_model(whisper_model_name, device=model_device)
        except Exception as e:
            raise RuntimeError(f"Lỗi tải Whisper: {e}")

        chunk_candidate_map = {}
        with ThreadPoolExecutor(max_workers=num_parallel_workers) as executor:
            future_to_idx = {executor.submit(_process_one_chunk, chunk, idx, audio_prompt_path, params, num_candidates, 1): idx for idx, chunk in enumerate(text_chunks)}
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try: chunk_candidate_map[idx] = future.result()
                except Exception: chunk_candidate_map[idx] = []

        for idx in sorted(chunk_candidate_map.keys()):
            candidates = chunk_candidate_map[idx]
            if not candidates: continue
            
            validation_results = [{'path': c['path'], 'score': whisper_check(c['path'], c['text'], whisper_model)[0]} for c in candidates]
            if validation_results:
                best_candidate = max(validation_results, key=lambda x: x['score'])
                wav, _ = torchaudio.load(best_candidate['path'])
                final_waveforms.append(wav)
        
        del whisper_model
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    if not final_waveforms: return None, 0
    return torch.cat(final_waveforms, dim=1), chatterbox_model.sr