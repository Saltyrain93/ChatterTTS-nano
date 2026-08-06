# --- START OF FILE utils.py ---

# utils.py
# Utility functions for the TTS server application.
# This module includes functions for audio processing, text manipulation,
# file system operations, and performance monitoring.

import os
import logging
import re
import time
import io
import uuid
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, Set, List
from pydub import AudioSegment

# --- NEWLY ADDED IMPORT ---
from datetime import timedelta


import shutil
import subprocess
import sys
import numpy as np
import soundfile as sf
import torchaudio  # For saving PyTorch tensors and potentially speed adjustment.
import torch
import tempfile
# Configuration manager to get paths dynamically.
# Assumes config.py and its config_manager are in the same directory or accessible via PYTHONPATH.
from config import get_predefined_voices_path, get_reference_audio_path, config_manager

# Optional import for librosa (for audio resampling, e.g., Opus encoding and time stretching)
try:
    import librosa

    LIBROSA_AVAILABLE = True
    logger = logging.getLogger(
        __name__
    )  # Initialize logger here if librosa is available
    logger.info(
        "Librosa library found and will be used for audio resampling and time stretching."
    )
except ImportError:
    LIBROSA_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning(
        "Librosa library not found. Advanced audio resampling features (e.g., for Opus encoding) "
        "and pitch-preserving speed adjustment will be limited. Speed adjustment will fall back to basic method if enabled."
    )

# Optional import for Parselmouth (for unvoiced segment detection)
try:
    import parselmouth

    PARSELMOUTH_AVAILABLE = True
    logger.info(
        "Parselmouth library found and will be used for unvoiced segment removal if enabled."
    )
except ImportError:
    PARSELMOUTH_AVAILABLE = False
    logger.warning(
        "Parselmouth library not found. Unvoiced segment removal feature will be disabled."
    )

try:
    import docx
except ImportError:
    logger.warning("python-docx not found. DOCX file reading will be disabled.")
    docx = None


try:
    import soundfile as sf
    SOUNDFILE_AVAILABLE = True
except ImportError:
    SOUNDFILE_AVAILABLE = False

try:
    import pyrnnoise
    PYRNNOISE_AVAILABLE = True
except ImportError:
    PYRNNOISE_AVAILABLE = False

logger = logging.getLogger(__name__)


def _get_startup_info():
    """Tạo startupinfo để ẩn cửa sổ console trên Windows khi gọi subprocess."""
    if os.name == 'nt':
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        return startupinfo
    return None


def _convert_to_pcm48k_mono(input_wav, output_wav):
    """
    Sử dụng FFmpeg để chuyển đổi file audio sang định dạng 48kHz, mono, 16-bit PCM,
    là định dạng tối ưu cho pyrnnoise.
    """
    try:
        command = [
            "ffmpeg", "-y", "-i", input_wav,
            "-ac", "1", "-ar", "48000", "-sample_fmt", "s16", output_wav
        ]
        subprocess.run(command, check=True, capture_output=True, startupinfo=_get_startup_info())
        logger.debug(f"Converted {input_wav} to 48kHz mono PCM at {output_wav}")
    except subprocess.CalledProcessError as e:
        logger.error(f"FFmpeg conversion to 48k mono failed. Error: {e.stderr.decode()}")
        raise # Ném lại lỗi để hàm gọi có thể bắt

def _run_pyrnnoise_denoiser(input_wav, output_wav):
    """
    Chạy bộ khử nhiễu pyrnnoise trên file audio đã được chuẩn hóa.
    Sử dụng API Python làm phương án chính.
    """
    if not SOUNDFILE_AVAILABLE:
        raise ImportError("Thư viện 'soundfile' chưa được cài đặt, không thể chạy pyrnnoise.")
        
    logger.info(f"Running pyrnnoise on {os.path.basename(input_wav)}...")
    rate, data = sf.read(input_wav)
    if rate != 48000:
        logger.warning(f"Input for pyrnnoise is not 48kHz (is {rate}Hz). Results may be suboptimal.")

    denoiser = pyrnnoise.RNNoise() # Mặc định dùng 48kHz
    denoised_data = denoiser.process_buffer(data.astype(np.int16)) # RNNoise mong đợi int16
    
    sf.write(output_wav, denoised_data, rate, subtype='PCM_16')
    logger.info(f"pyrnnoise saved denoised audio to {os.path.basename(output_wav)}")
    return True


def apply_pyrnnoise(wav_input_path: str) -> str:
    """
    Áp dụng thuật toán khử nhiễu RNNoise cho một file WAV.

    Hàm này sẽ:
    1. Lấy sample rate gốc của file.
    2. Chuyển file sang định dạng 48kHz mono 16-bit PCM.
    3. Chạy bộ khử nhiễu pyrnnoise.
    4. Chuyển file đã khử nhiễu về lại sample rate gốc.
    5. Lưu kết quả vào một file mới với hậu tố '_denoised'.
    6. Dọn dẹp các file tạm.

    Args:
        wav_input_path: Đường dẫn đến file WAV đầu vào.

    Returns:
        Đường dẫn đến file WAV đã khử nhiễu.
        Nếu có lỗi xảy ra hoặc các thư viện cần thiết không có sẵn,
        hàm sẽ trả về đường dẫn file gốc.
    """
    if not all([PYRNNOISE_AVAILABLE, LIBROSA_AVAILABLE, SOUNDFILE_AVAILABLE, check_ffmpeg()]):
        logger.warning("Một trong các thư viện (pyrnnoise, librosa, soundfile) hoặc FFmpeg không có sẵn. Bỏ qua bước khử nhiễu.")
        return wav_input_path

    # Tạo đường dẫn cho file đầu ra
    base, ext = os.path.splitext(wav_input_path)
    denoised_path = f"{base}_denoised{ext}"

    try:
        original_sr = librosa.get_samplerate(wav_input_path)
    except Exception as e:
        logger.error(f"Không thể đọc sample rate từ '{wav_input_path}': {e}")
        return wav_input_path # Trả về file gốc nếu không đọc được thông tin

    # Sử dụng thư mục tạm để chứa các file trung gian
    with tempfile.TemporaryDirectory(prefix="pyrnnoise-") as temp_dir:
        try:
            # Các file trung gian sẽ được tạo trong thư mục tạm này
            tmp_48kmono_path = os.path.join(temp_dir, "temp_48k_mono.wav")
            tmp_denoised_48k_path = os.path.join(temp_dir, "temp_denoised_48k.wav")

            # Bước 1: Chuyển sang định dạng tối ưu cho RNNoise
            _convert_to_pcm48k_mono(wav_input_path, tmp_48kmono_path)

            # Bước 2: Chạy bộ khử nhiễu
            success = _run_pyrnnoise_denoiser(tmp_48kmono_path, tmp_denoised_48k_path)
            if not success:
                logger.warning("Quá trình khử nhiễu pyrnnoise không thành công. Trả về file gốc.")
                return wav_input_path

            # Bước 3: Chuyển đổi lại sample rate gốc và lưu vào file đích
            logger.info(f"Chuyển đổi file đã khử nhiễu về lại sample rate {original_sr}Hz...")
            command = [
                "ffmpeg", "-y", "-i", tmp_denoised_48k_path,
                "-ar", str(original_sr), denoised_path
            ]
            subprocess.run(command, check=True, capture_output=True, startupinfo=_get_startup_info())
            
            logger.info(f"Đã tạo file khử nhiễu thành công tại: {denoised_path}")
            return denoised_path

        except Exception as e:
            logger.error(f"Đã xảy ra lỗi trong quá trình khử nhiễu: {e}", exc_info=True)
            # Nếu có lỗi, trả về file gốc để luồng xử lý không bị gián đoạn
            return wav_input_path


# --- Filename Sanitization ---
def sanitize_filename(filename: str) -> str:
    """
    Removes potentially unsafe characters and path components from a filename
    to make it safe for use in file paths. Replaces unsafe sequences with underscores.

    Args:
        filename: The original filename string.

    Returns:
        A sanitized filename string, ensuring it's not empty and reasonably short.
    """
    if not filename:
        # Generate a unique name if the input is empty.
        return f"unnamed_file_{uuid.uuid4().hex[:8]}"

    # Remove directory separators and leading/trailing whitespace.
    base_filename = Path(filename).name.strip()
    if not base_filename:
        return f"empty_basename_{uuid.uuid4().hex[:8]}"

    # Define a set of allowed characters (alphanumeric, underscore, hyphen, dot, space).
    # Spaces will be replaced by underscores later.
    safe_chars = set(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._- "
    )
    sanitized_list = []
    last_char_was_underscore = False

    for char in base_filename:
        if char in safe_chars:
            # Replace spaces with underscores.
            sanitized_list.append("_" if char == " " else char)
            last_char_was_underscore = char == " "
        elif not last_char_was_underscore:
            # Replace any disallowed character sequence with a single underscore.
            sanitized_list.append("_")
            last_char_was_underscore = True

    sanitized = "".join(sanitized_list).strip("_")

    # Prevent names starting with multiple dots or consisting only of dots/underscores.
    if not sanitized or sanitized.lstrip("._") == "":
        return f"sanitized_file_{uuid.uuid4().hex[:8]}"

    # Limit filename length (e.g., 100 characters), preserving the extension.
    max_len = 100
    if len(sanitized) > max_len:
        name_part, ext_part = os.path.splitext(sanitized)
        # Ensure extension is not overly long itself; common extensions are short.
        ext_part = ext_part[:10]  # Limit extension length just in case.
        name_part = name_part[
            : max_len - len(ext_part) - 1
        ]  # -1 for the dot if ext exists
        sanitized = name_part + ext_part
        logger.warning(
            f"Original filename '{base_filename}' was truncated to '{sanitized}' due to length limits."
        )

    if not sanitized:  # Should not happen with previous checks, but as a failsafe.
        return f"final_fallback_name_{uuid.uuid4().hex[:8]}"

    return sanitized


# --- Constants for Text Processing ---
# Set of common abbreviations to help with sentence splitting.
ABBREVIATIONS: Set[str] = {
    "mr.", "mrs.", "ms.", "dr.", "prof.", "rev.", "hon.", "st.", "etc.", "e.g.", "i.e.",
    "vs.", "approx.", "apt.", "dept.", "fig.", "gen.", "gov.", "inc.", "jr.", "sr.",
    "ltd.", "no.", "p.", "pp.", "vol.", "op.", "cit.", "ca.", "cf.", "ed.", "esp.",
    "et.", "al.", "ibid.", "id.", "inf.", "sup.", "viz.", "sc.", "fl.", "d.", "b.",
    "r.", "c.", "v.", "u.s.", "u.k.", "a.m.", "p.m.", "a.d.", "b.c.",
}

# Common titles that might appear without a period if cleaned by other means first.
TITLES_NO_PERIOD: Set[str] = {
    "mr", "mrs", "ms", "dr", "prof", "rev", "hon", "st", "sgt", "capt", "lt", "col", "gen",
}

# Regex patterns (pre-compiled for efficiency in text processing).
NUMBER_DOT_NUMBER_PATTERN = re.compile(r"(?<!\d\.)\d*\.\d+")
VERSION_PATTERN = re.compile(r"[vV]?\d+(\.\d+)+")
POTENTIAL_END_PATTERN = re.compile(r'([.!?])(["\']?)(\s+|$)')
BULLET_POINT_PATTERN = re.compile(r"(?:^|\n)\s*([-•*]|\d+\.)\s+")
NON_VERBAL_CUE_PATTERN = re.compile(r"(\([\w\s'-]+\))")


# --- Audio Processing Utilities ---
def encode_audio(
    audio_array: np.ndarray,
    sample_rate: int,
    output_format: str = "opus",
    target_sample_rate: Optional[int] = None,
) -> Optional[bytes]:
    """
    Encodes a NumPy audio array into the specified format (Opus or WAV) in memory.
    Can resample the audio to a target sample rate before encoding if specified.

    Args:
        audio_array: NumPy array containing audio data (expected as float32, range [-1, 1]).
        sample_rate: Sample rate of the input audio data.
        output_format: Desired output format ('opus', 'wav' or 'mp3').
        target_sample_rate: Optional target sample rate to resample to before encoding.

    Returns:
        Bytes object containing the encoded audio, or None if encoding fails.
    """
    if audio_array is None or audio_array.size == 0:
        logger.warning("encode_audio received empty or None audio array.")
        return None

    if audio_array.dtype != np.float32:
        if np.issubdtype(audio_array.dtype, np.integer):
            max_val = np.iinfo(audio_array.dtype).max
            audio_array = audio_array.astype(np.float32) / max_val
        else:
            audio_array = audio_array.astype(np.float32)
        logger.debug(f"Converted audio array to float32 for encoding.")

    if audio_array.ndim == 2 and audio_array.shape[1] == 1:
        audio_array = audio_array.squeeze(axis=1)
        logger.debug("Squeezed audio array from (samples, 1) to (samples,) for encoding.")
    elif audio_array.ndim > 1:
        logger.warning(f"Multi-channel audio (shape: {audio_array.shape}) provided to encode_audio. Using only the first channel.")
        audio_array = audio_array[:, 0]

    if (
        target_sample_rate is not None
        and target_sample_rate != sample_rate
        and LIBROSA_AVAILABLE
    ):
        try:
            logger.info(f"Resampling audio from {sample_rate}Hz to {target_sample_rate}Hz using Librosa.")
            audio_array = librosa.resample(y=audio_array, orig_sr=sample_rate, target_sr=target_sample_rate)
            sample_rate = target_sample_rate
        except Exception as e_resample:
            logger.error(f"Error resampling audio to {target_sample_rate}Hz: {e_resample}. Proceeding with original sample rate {sample_rate}.", exc_info=True)
    elif target_sample_rate is not None and target_sample_rate != sample_rate:
        logger.warning(f"Librosa not available. Cannot resample audio from {sample_rate}Hz to {target_sample_rate}Hz. Proceeding with original sample rate for encoding.")

    start_time = time.time()
    output_buffer = io.BytesIO()

    try:
        audio_to_write = audio_array
        rate_to_write = sample_rate

        if output_format == "opus":
            OPUS_SUPPORTED_RATES = {8000, 12000, 16000, 24000, 48000}
            TARGET_OPUS_RATE = 48000

            if rate_to_write not in OPUS_SUPPORTED_RATES:
                if LIBROSA_AVAILABLE:
                    logger.warning(f"Current sample rate {rate_to_write}Hz not directly supported by Opus. Resampling to {TARGET_OPUS_RATE}Hz using Librosa for Opus encoding.")
                    audio_to_write = librosa.resample(y=audio_array, orig_sr=rate_to_write, target_sr=TARGET_OPUS_RATE)
                    rate_to_write = TARGET_OPUS_RATE
                else:
                    logger.error(f"Librosa not available. Cannot resample audio from {rate_to_write}Hz for Opus encoding. Opus encoding may fail or produce poor quality.")
            sf.write(output_buffer, audio_to_write, rate_to_write, format="ogg", subtype="opus")

        elif output_format == "wav":
            audio_clipped = np.clip(audio_array, -1.0, 1.0)
            audio_int16 = (audio_clipped * 32767).astype(np.int16)
            audio_to_write = audio_int16
            sf.write(output_buffer, audio_to_write, rate_to_write, format="wav", subtype="pcm_16")

        elif output_format == "mp3":
            audio_clipped = np.clip(audio_array, -1.0, 1.0)
            audio_int16 = (audio_clipped * 32767).astype(np.int16)
            audio_segment = AudioSegment(audio_int16.tobytes(), frame_rate=sample_rate, sample_width=2, channels=1)
            audio_segment.export(output_buffer, format="mp3")

        else:
            logger.error(f"Unsupported output format requested for encoding: {output_format}")
            return None

        encoded_bytes = output_buffer.getvalue()
        end_time = time.time()
        logger.info(f"Encoded {len(encoded_bytes)} bytes to '{output_format}' at {rate_to_write}Hz in {end_time - start_time:.3f} seconds.")
        return encoded_bytes

    except ImportError as ie_sf:
        logger.critical(f"The 'soundfile' library or its dependency (libsndfile) is not installed or found. Audio encoding/saving is not possible. Please install it. Error: {ie_sf}")
        return None
    except Exception as e:
        logger.error(f"Error encoding audio to '{output_format}': {e}", exc_info=True)
        return None

def normalize_with_ffmpeg(input_wav, output_wav, method="ebu", i=-24, tp=-2, lra=7):
    if method == "ebu":
        loudnorm = f"loudnorm=I={i}:TP={tp}:LRA={lra}"
        (
            ffmpeg.input(input_wav)
            .output(output_wav, af=loudnorm)
            .overwrite_output()
            .run(quiet=True)
        )
    elif method == "peak":
        (
            ffmpeg.input(input_wav)
            .output(output_wav, af="alimiter=limit=-2dB")
            .overwrite_output()
            .run(quiet=True)
        )
    else:
        raise ValueError("Unknown normalization method.")
    os.replace(output_wav, input_wav)

def apply_auto_editor(wav_input_path, threshold=0.06, margin="0.2s"):
    """
    Chạy auto-editor để cắt khoảng lặng và trả về đường dẫn file mới.
    """
    cleaned_output = wav_input_path.replace(".wav", "_cleaned.wav")
    try:
        auto_editor_cmd = [
            "auto-editor", "--edit", f"audio:threshold={threshold}", "--margin", str(margin),
            "--export", "audio", wav_input_path, "-o", cleaned_output
        ]
        subprocess.run(auto_editor_cmd, check=True, capture_output=True, text=True)
        return cleaned_output
    except Exception as e:
        logger.error(f"Auto-editor post-processing failed: {e}")
        return wav_input_path

def save_audio_to_file(audio_array: np.ndarray, sample_rate: int, file_path_str: str) -> bool:
    """
    Saves a NumPy audio array to a WAV file.
    """
    if audio_array is None or audio_array.size == 0:
        logger.warning("save_audio_to_file received empty or None audio array.")
        return False

    file_path = Path(file_path_str)
    if file_path.suffix.lower() != ".wav":
        logger.warning(f"File path '{file_path_str}' does not end with .wav. Appending .wav extension.")
        file_path = file_path.with_suffix(".wav")

    start_time = time.time()
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)

        if audio_array.dtype != np.float32:
            if np.issubdtype(audio_array.dtype, np.integer):
                max_val = np.iinfo(audio_array.dtype).max
                audio_array = audio_array.astype(np.float32) / max_val
            else:
                audio_array = audio_array.astype(np.float32)

        audio_clipped = np.clip(audio_array, -1.0, 1.0)
        audio_int16 = (audio_clipped * 32767).astype(np.int16)

        sf.write(str(file_path), audio_int16, sample_rate, format="wav", subtype="pcm_16")
        end_time = time.time()
        logger.info(f"Saved WAV file to {file_path} in {end_time - start_time:.3f} seconds.")
        return True
    except ImportError:
        logger.critical("SoundFile library not found. Cannot save audio.")
        return False
    except Exception as e:
        logger.error(f"Error saving WAV file to {file_path}: {e}", exc_info=True)
        return False

def save_audio_tensor_to_file(audio_tensor: torch.Tensor, sample_rate: int, file_path_str: str, output_format: str = "wav") -> bool:
    """
    Saves a PyTorch audio tensor to a file using torchaudio.
    """
    if audio_tensor is None or audio_tensor.numel() == 0:
        logger.warning("save_audio_tensor_to_file received empty or None audio tensor.")
        return False

    file_path = Path(file_path_str)
    start_time = time.time()
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        audio_tensor_cpu = audio_tensor.cpu()
        if audio_tensor_cpu.ndim == 1:
            audio_tensor_cpu = audio_tensor_cpu.unsqueeze(0)

        torchaudio.save(str(file_path), audio_tensor_cpu, sample_rate, format=output_format)
        end_time = time.time()
        logger.info(f"Saved audio tensor to {file_path} (format: {output_format}) in {end_time - start_time:.3f} seconds.")
        return True
    except Exception as e:
        logger.error(f"Error saving audio tensor to {file_path}: {e}", exc_info=True)
        return False

# --- Audio Manipulation Utilities ---
def apply_speed_factor(audio_tensor: torch.Tensor, sample_rate: int, speed_factor: float) -> Tuple[torch.Tensor, int]:
    # ... (content of this function is unchanged)
    if speed_factor == 1.0: return audio_tensor, sample_rate
    if speed_factor <= 0: return audio_tensor, sample_rate
    audio_tensor_cpu = audio_tensor.cpu()
    if audio_tensor_cpu.ndim == 2:
        if audio_tensor_cpu.shape[0] == 1: audio_tensor_cpu = audio_tensor_cpu.squeeze(0)
        elif audio_tensor_cpu.shape[1] == 1: audio_tensor_cpu = audio_tensor_cpu.squeeze(1)
        else: audio_tensor_cpu = audio_tensor_cpu[0, :]
    if audio_tensor_cpu.ndim != 1: return audio_tensor, sample_rate
    if LIBROSA_AVAILABLE:
        try:
            audio_np = audio_tensor_cpu.numpy()
            stretched_audio_np = librosa.effects.time_stretch(y=audio_np, rate=speed_factor)
            speed_adjusted_tensor = torch.from_numpy(stretched_audio_np)
            return speed_adjusted_tensor, sample_rate
        except Exception: return audio_tensor, sample_rate
    else: return audio_tensor, sample_rate

def trim_lead_trail_silence(audio_array: np.ndarray, sample_rate: int, silence_threshold_db: float = -40.0, min_silence_duration_ms: int = 100, padding_ms: int = 50) -> np.ndarray:
    # ... (content of this function is unchanged)
    if audio_array is None or audio_array.size == 0: return audio_array
    try:
        if not LIBROSA_AVAILABLE: return audio_array
        top_db_threshold = abs(silence_threshold_db)
        trimmed_audio, index = librosa.effects.trim(y=audio_array, top_db=top_db_threshold, frame_length=2048, hop_length=512)
        start_sample, end_sample = index[0], index[1]
        padding_samples = int((padding_ms / 1000.0) * sample_rate)
        final_start = max(0, start_sample - padding_samples)
        final_end = min(len(audio_array), end_sample + padding_samples)
        if final_end > final_start:
            if index[0] > 0 or index[1] < len(audio_array):
                return audio_array[final_start:final_end]
        return audio_array
    except Exception: return audio_array

def fix_internal_silence(audio_array: np.ndarray, sample_rate: int, silence_threshold_db: float = -40.0, min_silence_to_fix_ms: int = 700, max_allowed_silence_ms: int = 300) -> np.ndarray:
    # ... (content of this function is unchanged)
    if audio_array is None or audio_array.size == 0: return audio_array
    try:
        if not LIBROSA_AVAILABLE: return audio_array
        top_db_threshold = abs(silence_threshold_db)
        min_silence_len_samples = int((min_silence_to_fix_ms / 1000.0) * sample_rate)
        max_silence_samples_to_keep = int((max_allowed_silence_ms / 1000.0) * sample_rate)
        non_silent_intervals = librosa.effects.split(y=audio_array, top_db=top_db_threshold, frame_length=2048, hop_length=512)
        if len(non_silent_intervals) <= 1: return audio_array
        fixed_audio_parts = []
        last_nonsilent_end = 0
        for i, (start_sample, end_sample) in enumerate(non_silent_intervals):
            silence_duration_samples = start_sample - last_nonsilent_end
            if silence_duration_samples > 0:
                if silence_duration_samples >= min_silence_len_samples:
                    silence_to_add = audio_array[last_nonsilent_end : last_nonsilent_end + max_silence_samples_to_keep]
                    fixed_audio_parts.append(silence_to_add)
                else:
                    fixed_audio_parts.append(audio_array[last_nonsilent_end:start_sample])
            fixed_audio_parts.append(audio_array[start_sample:end_sample])
            last_nonsilent_end = end_sample
        if last_nonsilent_end < len(audio_array):
            trailing_segment = audio_array[last_nonsilent_end:]
            silence_duration_samples = len(audio_array) - last_nonsilent_end
            if silence_duration_samples > 0:
                if silence_duration_samples >= min_silence_len_samples:
                    fixed_audio_parts.append(audio_array[last_nonsilent_end : last_nonsilent_end + max_silence_samples_to_keep])
                else:
                    fixed_audio_parts.append(trailing_segment)
        if not fixed_audio_parts: return audio_array
        return np.concatenate(fixed_audio_parts)
    except Exception: return audio_array

def remove_long_unvoiced_segments(audio_array: np.ndarray, sample_rate: int, min_unvoiced_duration_ms: int = 300, pitch_floor: float = 75.0, pitch_ceiling: float = 600.0) -> np.ndarray:
    # ... (content of this function is unchanged)
    if not PARSELMOUTH_AVAILABLE: return audio_array
    if audio_array is None or audio_array.size == 0: return audio_array
    try:
        sound = parselmouth.Sound(audio_array.astype(np.float64), sampling_frequency=sample_rate)
        pitch = sound.to_pitch(pitch_floor=pitch_floor, pitch_ceiling=pitch_ceiling)
        voiced_unvoiced = pitch.get_VoicedVoicelessUnvoiced()
        segments_to_keep = []
        current_segment_start_sample = 0
        min_unvoiced_samples = int((min_unvoiced_duration_ms / 1000.0) * sample_rate)
        for i in range(len(voiced_unvoiced.time_intervals)):
            interval_start_time, interval_end_time, is_voiced_str = voiced_unvoiced.time_intervals[i]
            is_voiced = is_voiced_str == "voiced"
            interval_start_sample = int(interval_start_time * sample_rate)
            interval_end_sample = int(interval_end_time * sample_rate)
            interval_duration_samples = interval_end_sample - interval_start_sample
            if is_voiced:
                segments_to_keep.append(audio_array[current_segment_start_sample:interval_end_sample])
                current_segment_start_sample = interval_end_sample
            else:
                if interval_duration_samples < min_unvoiced_samples:
                    segments_to_keep.append(audio_array[current_segment_start_sample:interval_end_sample])
                    current_segment_start_sample = interval_end_sample
                else:
                    if interval_start_sample > current_segment_start_sample:
                        segments_to_keep.append(audio_array[current_segment_start_sample:interval_start_sample])
                    current_segment_start_sample = interval_end_sample
        if current_segment_start_sample < len(audio_array):
            segments_to_keep.append(audio_array[current_segment_start_sample:])
        if not segments_to_keep: return audio_array
        return np.concatenate(segments_to_keep)
    except Exception: return audio_array

# --- Text Processing Utilities ---
def _is_valid_sentence_end(text: str, period_index: int) -> bool:
    # ... (content of this function is unchanged)
    word_start_before_period = period_index - 1
    scan_limit = max(0, period_index - 10)
    while word_start_before_period >= scan_limit and not text[word_start_before_period].isspace():
        word_start_before_period -= 1
    word_before_period = text[word_start_before_period + 1 : period_index + 1].lower()
    if word_before_period in ABBREVIATIONS: return False
    context_start = max(0, period_index - 10)
    context_end = min(len(text), period_index + 10)
    context_segment = text[context_start:context_end]
    relative_period_index_in_context = period_index - context_start
    for pattern in [NUMBER_DOT_NUMBER_PATTERN, VERSION_PATTERN]:
        for match in pattern.finditer(context_segment):
            if match.start() <= relative_period_index_in_context < match.end():
                is_last_char_of_numeric_match = (relative_period_index_in_context == match.end() - 1)
                is_followed_by_space_or_eos = (period_index + 1 == len(text) or text[period_index + 1].isspace())
                if not (is_last_char_of_numeric_match and is_followed_by_space_or_eos):
                    return False
    return True

def _split_text_by_punctuation(text: str) -> List[str]:
    # ... (content of this function is unchanged)
    sentences: List[str] = []
    last_split_index = 0
    text_length = len(text)
    for match in POTENTIAL_END_PATTERN.finditer(text):
        punctuation_char_index = match.start(1)
        punctuation_char = text[punctuation_char_index]
        slice_end_after_punctuation = match.start(1) + 1 + len(match.group(2) or "")
        if punctuation_char in ["!", "?"]:
            current_sentence_text = text[last_split_index:slice_end_after_punctuation].strip()
            if current_sentence_text: sentences.append(current_sentence_text)
            last_split_index = match.end()
            continue
        if punctuation_char == ".":
            if (punctuation_char_index > 0 and text[punctuation_char_index - 1] == ".") or (punctuation_char_index < text_length - 1 and text[punctuation_char_index + 1] == "."):
                continue
            if _is_valid_sentence_end(text, punctuation_char_index):
                current_sentence_text = text[last_split_index:slice_end_after_punctuation].strip()
                if current_sentence_text: sentences.append(current_sentence_text)
                last_split_index = match.end()
    remaining_text_segment = text[last_split_index:].strip()
    if remaining_text_segment: sentences.append(remaining_text_segment)
    sentences = [s for s in sentences if s]
    if not sentences and text.strip(): return [text.strip()]
    return sentences

def split_into_sentences(text: str) -> List[str]:
    # ... (content of this function is unchanged)
    if not text or text.isspace(): return []
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    bullet_point_matches = list(BULLET_POINT_PATTERN.finditer(text))
    if bullet_point_matches:
        processed_sentences: List[str] = []
        current_position = 0
        for i, bullet_match in enumerate(bullet_point_matches):
            bullet_actual_start_index = bullet_match.start()
            if i == 0 and bullet_actual_start_index > current_position:
                pre_bullet_segment = text[current_position:bullet_actual_start_index].strip()
                if pre_bullet_segment: processed_sentences.extend(s for s in _split_text_by_punctuation(pre_bullet_segment) if s)
            next_bullet_start_index = (bullet_point_matches[i + 1].start() if i + 1 < len(bullet_point_matches) else len(text))
            bullet_item_segment = text[bullet_actual_start_index:next_bullet_start_index].strip()
            if bullet_item_segment: processed_sentences.append(bullet_item_segment)
            current_position = next_bullet_start_index
        if current_position < len(text):
            post_bullet_segment = text[current_position:].strip()
            if post_bullet_segment: processed_sentences.extend(s for s in _split_text_by_punctuation(post_bullet_segment) if s)
        return [s for s in processed_sentences if s]
    else: return _split_text_by_punctuation(text)

def _preprocess_and_segment_text(full_text: str) -> List[Tuple[Optional[str], str]]:
    # ... (content of this function is unchanged)
    if not full_text or full_text.isspace(): return []
    placeholder_tag: Optional[str] = None
    segmented_with_tags: List[Tuple[Optional[str], str]] = []
    parts_and_cues = NON_VERBAL_CUE_PATTERN.split(full_text)
    for part in parts_and_cues:
        if not part or part.isspace(): continue
        if NON_VERBAL_CUE_PATTERN.fullmatch(part):
            segmented_with_tags.append((placeholder_tag, part.strip()))
        else:
            sentences_from_part = split_into_sentences(part.strip())
            for sentence in sentences_from_part:
                if sentence: segmented_with_tags.append((placeholder_tag, sentence))
    if not segmented_with_tags and full_text.strip():
        segmented_with_tags.append((placeholder_tag, full_text.strip()))
    return segmented_with_tags

def chunk_text_by_sentences(full_text: str, chunk_size: int) -> List[str]:
    # ... (content of this function is unchanged)
    if not full_text or full_text.isspace(): return []
    if chunk_size <= 0: chunk_size = float("inf")
    processed_segments = _preprocess_and_segment_text(full_text)
    if not processed_segments: return []
    text_chunks: List[str] = []
    current_chunk_sentences: List[str] = []
    current_chunk_length = 0
    for (_, segment_text) in processed_segments:
        segment_len = len(segment_text)
        if not current_chunk_sentences:
            current_chunk_sentences.append(segment_text)
            current_chunk_length = segment_len
        elif current_chunk_length + 1 + segment_len <= chunk_size:
            current_chunk_sentences.append(segment_text)
            current_chunk_length += 1 + segment_len
        else:
            if current_chunk_sentences: text_chunks.append(" ".join(current_chunk_sentences))
            current_chunk_sentences = [segment_text]
            current_chunk_length = segment_len
        if current_chunk_length > chunk_size and len(current_chunk_sentences) == 1:
            text_chunks.append(" ".join(current_chunk_sentences))
            current_chunk_sentences = []
            current_chunk_length = 0
    if current_chunk_sentences: text_chunks.append(" ".join(current_chunk_sentences))
    text_chunks = [chunk for chunk in text_chunks if chunk.strip()]
    if not text_chunks and full_text.strip(): return [full_text.strip()]
    return text_chunks

def read_txt_file(filepath: str) -> str:
    """Đọc nội dung văn bản từ file .txt."""
    try:
        with open(filepath, "r", encoding="utf-8-sig") as f:
            return f.read()
    except Exception as e:
        logger.error(f"Failed to read txt file {filepath}: {e}")
        raise

def read_docx_file(filepath: str) -> str:
    """Đọc nội dung văn bản từ file .docx."""
    if docx is None:
        raise ImportError("Thư viện 'python-docx' chưa được cài đặt. Không thể đọc file .docx.")
    try:
        doc = docx.Document(filepath)
        return "\n".join(p.text for p in doc.paragraphs)
    except Exception as e:
        logger.error(f"Failed to read docx file {filepath}: {e}")
        raise

# --- File System Utilities ---
def get_valid_reference_files() -> List[str]:
    # ... (content of this function is unchanged)
    ref_audio_dir_path = get_reference_audio_path()
    valid_files: List[str] = []
    allowed_extensions = (".wav", ".mp3")
    try:
        if ref_audio_dir_path.is_dir():
            for item in ref_audio_dir_path.iterdir():
                if (item.is_file() and not item.name.startswith(".") and item.suffix.lower() in allowed_extensions):
                    valid_files.append(item.name)
        else:
            ref_audio_dir_path.mkdir(parents=True, exist_ok=True)
    except Exception: pass
    return sorted(valid_files)

def get_predefined_voices() -> List[Dict[str, str]]:
    # ... (content of this function is unchanged)
    voices_dir_path = get_predefined_voices_path()
    predefined_voice_list: List[Dict[str, str]] = []
    allowed_extensions = (".wav", ".mp3")
    try:
        if not voices_dir_path.is_dir():
            voices_dir_path.mkdir(parents=True, exist_ok=True)
            return []
        temp_voice_info_list = []
        for item in voices_dir_path.iterdir():
            if (item.is_file() and not item.name.startswith(".") and item.suffix.lower() in allowed_extensions):
                base_name = item.stem
                formatted_display_name = base_name.replace("_", " ").replace("-", " ")
                formatted_display_name = " ".join(word.capitalize() for word in formatted_display_name.split())
                if not formatted_display_name: formatted_display_name = base_name
                temp_voice_info_list.append({"original_filename": item.name, "display_name_base": formatted_display_name})
        temp_voice_info_list.sort(key=lambda x: x["display_name_base"].lower())
        display_name_counts: Dict[str, int] = {}
        for voice_info in temp_voice_info_list:
            base_display = voice_info["display_name_base"]
            final_display_name = base_display
            if base_display in display_name_counts:
                display_name_counts[base_display] += 1
                final_display_name = f"{base_display} ({display_name_counts[base_display]})"
            else:
                display_name_counts[base_display] = 1
            predefined_voice_list.append({"display_name": final_display_name, "filename": voice_info["original_filename"]})
        predefined_voice_list.sort(key=lambda x: x["display_name"].lower())
    except Exception:
        predefined_voice_list = []
    return predefined_voice_list

def validate_reference_audio(file_path: Path, max_duration_sec: Optional[int] = None) -> Tuple[bool, str]:
    # ... (content of this function is unchanged)
    if not file_path.exists() or not file_path.is_file(): return False, f"Reference audio file not found at: {file_path}"
    if file_path.suffix.lower() not in [".wav", ".mp3"]: return False, "Invalid reference audio file type. Please use WAV or MP3 format."
    if max_duration_sec is not None and max_duration_sec > 0:
        try:
            audio_info = sf.info(str(file_path))
            duration = audio_info.duration
            if duration <= 0: return (False, f"Reference audio file '{file_path.name}' has zero or negative duration.")
            if duration > max_duration_sec: return (False, f"Reference audio duration ({duration:.2f}s) exceeds maximum allowed ({max_duration_sec}s).")
        except Exception: pass
    return True, "Reference audio appears valid."

# --- Performance Monitoring Utility ---
class PerformanceMonitor:
    # ... (content of this class is unchanged)
    def __init__(self, enabled: bool = True, logger_instance: Optional[logging.Logger] = None):
        self.enabled: bool = enabled
        self.logger = logger_instance if logger_instance is not None else logging.getLogger(__name__)
        self.start_time: float = 0.0
        self.events: List[Tuple[str, float]] = []
        if self.enabled:
            self.start_time = time.monotonic()
            self.events.append(("Monitoring Started", self.start_time))
    def record(self, event_name: str):
        if not self.enabled: return
        self.events.append((event_name, time.monotonic()))
    def report(self, log_level: int = logging.DEBUG) -> str:
        if not self.enabled or not self.events: return "Performance monitoring was disabled or no events recorded."
        report_lines = ["Performance Report:"]
        last_event_time = self.events[0][1]
        for i in range(1, len(self.events)):
            event_name, timestamp = self.events[i]
            prev_event_name, _ = self.events[i - 1]
            duration_since_last = timestamp - last_event_time
            duration_since_start = timestamp - self.start_time
            report_lines.append(f"  - Event: '{event_name}' (after '{prev_event_name}') took {duration_since_last:.4f}s. Total elapsed: {duration_since_start:.4f}s")
            last_event_time = timestamp
        total_duration = self.events[-1][1] - self.start_time
        report_lines.append(f"Total Monitored Duration: {total_duration:.4f}s")
        full_report_str = "\n".join(report_lines)
        if self.logger: self.logger.log(log_level, full_report_str)
        return full_report_str

# --- FFMPEG and System Utilities (ADDED FOR GUI) ---

# --- START OF NEWLY ADDED FUNCTIONS (FIX FOR threads.py) ---

def create_temp_dir(prefix="chatterbox-temp-") -> str:
    """
    Creates a new temporary directory and returns its path.
    """
    try:
        temp_dir = tempfile.mkdtemp(prefix=prefix)
        logger.debug(f"Created temporary directory: {temp_dir}")
        return temp_dir
    except Exception as e:
        logger.error(f"Failed to create temporary directory: {e}", exc_info=True)
        raise

def get_audio_duration_ms(file_path: str) -> int:
    """Gets the duration of an audio file in milliseconds."""
    try:
        info = sf.info(file_path)
        return int(info.duration * 1000)
    except Exception as e:
        logger.error(f"Could not get duration for {file_path}: {e}")
        return 0

def _format_srt_timestamp(ms: int) -> str:
    """Helper to format milliseconds into HH:MM:SS,ms for SRT."""
    td = timedelta(milliseconds=ms)
    total_seconds = int(td.total_seconds())
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    milliseconds = td.microseconds // 1000
    return f"{hours:02}:{minutes:02}:{seconds:02},{milliseconds:03}"

def format_srt_line(index: int, start_ms: int, end_ms: int, text: str) -> str:
    """Formats a single line for an SRT file."""
    start_time = _format_srt_timestamp(start_ms)
    end_time = _format_srt_timestamp(end_ms)
    # Thêm một dòng trống sau text để tuân thủ định dạng SRT
    return f"{index}\n{start_time} --> {end_time}\n{text}\n"

def concat_audio_files_ffmpeg(file_list: List[str], output_path: str):
    """
    Creates a temporary file list and uses FFmpeg to concatenate audio files.
    """
    if not file_list:
        logger.warning("Concat received an empty file list. Doing nothing.")
        return
    
    # Use a temporary directory for the list file
    with tempfile.TemporaryDirectory(prefix="ffmpeg-concat-") as temp_dir:
        list_file_path = os.path.join(temp_dir, "concat_list.txt")
        
        with open(list_file_path, 'w', encoding='utf-8') as f:
            for path in file_list:
                # Use absolute paths and escape properly for FFmpeg
                abs_path = os.path.abspath(path)
                f.write(f"file '{abs_path}'\n")
        
        # Use the existing _run_ffmpeg_command helper for consistency
        command = [
            'ffmpeg', '-y', '-f', 'concat', '-safe', '0', 
            '-i', list_file_path, 
            '-c', 'copy', os.path.abspath(output_path)
        ]
        _run_ffmpeg_command(command, temp_dir)
        logger.info(f"Successfully concatenated {len(file_list)} files into {output_path}")

def safe_move_file(src, dst):
    """Moves a file, overwriting the destination if it exists."""
    try:
        shutil.move(src, dst)
        logger.info(f"Moved {src} to {dst}")
    except Exception as e:
        logger.error(f"Failed to move file from {src} to {dst}: {e}")
        raise

# --- END OF NEWLY ADDED FUNCTIONS ---


def _get_startup_info():
    """Tạo startupinfo để ẩn cửa sổ console trên Windows."""
    if os.name == 'nt':
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        return startupinfo
    return None

def check_ffmpeg():
    """Kiểm tra xem FFmpeg có trong PATH không."""
    try:
        subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True, startupinfo=_get_startup_info())
        logger.info("FFmpeg is available.")
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        logger.error("FFmpeg not found in system PATH.")
        return False

def _run_ffmpeg_command(command, temp_dir):
    """Hàm helper để chạy một lệnh FFmpeg và xử lý lỗi."""
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        cwd=temp_dir,
        startupinfo=_get_startup_info(),
        encoding='utf-8',
        errors='ignore'
    )
    if result.returncode != 0:
        error_message = f"FFmpeg thất bại. Xem chi tiết lỗi trong console.\n\nLỗi:\n{result.stderr}"
        logger.error(f"--- FFMPEG ERROR ---\nSTDOUT: {result.stdout}\nSTDERR: {result.stderr}\n--------------------")
        raise RuntimeError(error_message)

def run_ffmpeg_concat(file_list_path, output_path, temp_dir):
    """Chạy FFmpeg để ghép các file audio từ một file list."""
    # Ensure output_path is absolute to avoid issues with cwd
    abs_output_path = os.path.abspath(output_path)
    command = ['ffmpeg', '-f', 'concat', '-safe', '0', '-i', file_list_path, '-c', 'copy', '-y', abs_output_path]
    _run_ffmpeg_command(command, temp_dir)

def run_ffmpeg_speed_change(input_path, output_path, speed, temp_dir):
    """Chạy FFmpeg để thay đổi tốc độ audio."""
    safe_speed = max(0.5, min(100.0, speed))
    # Ensure output_path is absolute
    abs_output_path = os.path.abspath(output_path)
    command = ['ffmpeg', '-i', input_path, '-filter:a', f'atempo={safe_speed}', '-y', abs_output_path]
    _run_ffmpeg_command(command, temp_dir)

def open_folder(path):
    """Mở một thư mục trong trình quản lý file của hệ điều hành."""
    try:
        if sys.platform == "win32":
            os.startfile(path)
        elif sys.platform == "darwin": # macOS
            subprocess.run(["open", path])
        else: # Linux
            subprocess.run(["xdg-open", path])
    except Exception as e:
        logger.warning(f"Không thể tự động mở thư mục '{path}': {e}")