# --- START OF FILE threads.py ---

import os
import time
import traceback
import torch
import tempfile
import utils
import engine
import random
import shutil
from PyQt5.QtCore import QThread, pyqtSignal
from config import get_output_path

# ===============================================================
#  THREAD: TTSSynthesisThread (Sequential, Memory Optimized, with Advanced Silence Handling)
# ===============================================================
class TTSSynthesisThread(QThread):
    # Các tín hiệu (signals) để giao tiếp với giao diện GUI
    progress_update = pyqtSignal(str)
    finished = pyqtSignal(str, int, str)  # (saved_path, used_seed, srt_data)
    error = pyqtSignal(str)

    def __init__(self, text, audio_prompt_path, params, options, parent=None):
        super().__init__(parent)
        self.text = text.strip()
        self.params = params or {}
        self.options = options or {}
        self.audio_prompt_path = audio_prompt_path
        self._stop_flag = False

        # Xử lý seed và tạo đường dẫn file output ngay từ đầu
        user_seed_input = self.params.get('seed', 0)
        if user_seed_input == 0:
            self.final_seed_used = random.randint(1, 2**32 - 1)
        else:
            self.final_seed_used = user_seed_input
        # Cập nhật lại seed sẽ được sử dụng cho tất cả các câu
        self.params['seed'] = self.final_seed_used

        output_dir = get_output_path(ensure_absolute=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        base_filename = f"tts_{timestamp}_seed{self.final_seed_used}"
        self.output_path = str(output_dir / f"{base_filename}.wav")

    def stop(self):
        self._stop_flag = True

    def run(self):
        MAX_REASONABLE_DURATION_SEC = 60.0

        try:
            if not self.text:
                raise ValueError("Không có nội dung để tổng hợp.")

            start_time = time.time()
            temp_dir = utils.create_temp_dir()
            
            sr = 24000
            srt_lines = []
            wav_paths_for_concat = []
            current_time_ms = 0

            lines = utils.split_into_sentences(self.text)
            total_lines = len(lines)
            
            if not total_lines:
                raise ValueError("Không tìm thấy câu nào hợp lệ trong văn bản.")

            for i, sentence in enumerate(lines):
                if self._stop_flag:
                    self.progress_update.emit("🛑 Đã dừng theo yêu cầu người dùng.")
                    break
                
                wav_tensor = None
                for attempt in range(1, 4):
                    self.progress_update.emit(f"Đang xử lý câu {i+1}/{total_lines} (lần thử {attempt}/3)...")
                    try:
                        with torch.inference_mode(), torch.cuda.amp.autocast(dtype=torch.float16):
                            temp_wav_tensor, sr_from_engine = engine.synthesize(
                                text=sentence,
                                audio_prompt_path=self.audio_prompt_path,
                                temperature=self.params.get("temperature", 0.8),
                                exaggeration=self.params.get("exaggeration", 0.5),
                                cfg_weight=self.params.get("cfg_weight", 0.5),
                                seed=self.params.get("seed"),
                                language=self.params.get("language", "vi")
                            )
                        
                        if sr_from_engine: sr = sr_from_engine

                        if temp_wav_tensor is None:
                            time.sleep(1.0)
                            continue

                        duration_seconds = temp_wav_tensor.shape[-1] / sr
                        
                        if duration_seconds > MAX_REASONABLE_DURATION_SEC:
                            self.progress_update.emit(f"Lần thử {attempt} tạo ra audio quá dài ({duration_seconds:.1f}s), tự động thử lại...")
                            time.sleep(1.0)
                            continue
                        
                        wav_tensor = temp_wav_tensor
                        break

                    except Exception as e:
                        self.progress_update.emit(f"Lỗi GPU (lần {attempt}): {e}")
                        time.sleep(1.0)
                
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                if wav_tensor is None:
                    self.progress_update.emit(f"[⚠️] Bỏ qua câu '{sentence}' (thất bại sau 3 lần thử).")
                    continue
                
                # --- QUY TRÌNH DỌN DẸP AUDIO 2 BƯỚC ---
                audio_np = wav_tensor.cpu().numpy().squeeze()
                
                # BƯỚC 1: Rút ngắn các khoảng lặng DÀI BÊN TRONG câu.
                # Ví dụ: nếu có khoảng lặng dài hơn 1.5s, nó sẽ bị rút xuống còn 0.7s.
                internal_fixed_np = utils.fix_internal_silence(
                    audio_np,
                    sample_rate=sr,
                    max_allowed_silence_ms=700,
                    min_silence_to_fix_ms=1500 
                )
                
                # BƯỚC 2: Cắt bỏ khoảng lặng thừa ở ĐẦU và CUỐI câu.
                final_trimmed_np = utils.trim_lead_trail_silence(
                    internal_fixed_np, # Dùng kết quả đã được xử lý ở bước 1
                    sample_rate=sr,
                    silence_threshold_db=-40.0,
                    padding_ms=150 # Giữ lại một chút im lặng tự nhiên
                )
                # --- KẾT THÚC QUY TRÌNH DỌN DẸP ---

                out_path = os.path.join(temp_dir, f"{i:04d}.wav")
                utils.save_audio_to_file(final_trimmed_np, sr, out_path) # Lưu file đã sạch sẽ
                
                wav_paths_for_concat.append(out_path)
                
                dur_ms = utils.get_audio_duration_ms(out_path)
                start_ms = current_time_ms
                end_ms = current_time_ms + dur_ms
                current_time_ms += dur_ms
                srt_lines.append(utils.format_srt_line(i + 1, start_ms, end_ms, sentence))
            
            self.progress_update.emit("🔹 Đang ghép các file audio...")
            if not wav_paths_for_concat:
                raise RuntimeError("Không tạo được file audio nào từ các câu đã cho.")
                
            utils.concat_audio_files_ffmpeg(wav_paths_for_concat, self.output_path)
            
            srt_path = os.path.splitext(self.output_path)[0] + ".srt"
            srt_data = "\n".join(srt_lines)
            with open(srt_path, "w", encoding="utf-8") as f:
                f.write(srt_data)
            
            shutil.rmtree(temp_dir)

            total_duration = time.time() - start_time
            self.progress_update.emit(f"✅ Hoàn tất tổng hợp trong {total_duration:.2f}s.")
            
            self.finished.emit(self.output_path, self.final_seed_used, srt_data)

        except Exception as e:
            tb = traceback.format_exc()
            self.error.emit(f"Lỗi tổng hợp:\n{e}\n\nTraceback:\n{tb}")
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# ===============================================================
#  TEST LISTEN FUNCTION (Không thay đổi)
# ===============================================================
# Trong file threads.py

def run_test_listen_task(text, voice_path, params):
    try:
        seed_to_use = params.get('seed', 0)
        if seed_to_use == 0:
            seed_to_use = random.randint(1, 2**32 - 1)
        params['seed'] = seed_to_use

        # Gọi thẳng vào engine mới, không cần autocast vì FasterQwen đã tự lo
        with torch.inference_mode():
            wav_tensor, sr = engine.synthesize(
                text=text,
                audio_prompt_path=voice_path,
                temperature=params.get("temperature", 0.8),
                seed=params.get("seed"),
                language=params.get("language", "vi")
            )
            
        if wav_tensor is None:
            raise RuntimeError("Engine không tạo được audio.")

        import time
        unique_name = f"_temp_listen_{int(time.time()*1000)}.wav"
        temp_path = os.path.join(tempfile.gettempdir(), unique_name)
        # Utils của bạn mong đợi tensor lưu file, wav_tensor đang có chuẩn shape [1, samples]
        utils.save_audio_tensor_to_file(wav_tensor.cpu(), sr, temp_path)
        return temp_path, None
        
    except Exception as e:
        print(f"[LỖI] run_test_listen_task thất bại: {e}")
        return None, str(e)


# ===============================================================
#  THREAD: DialogueSynthesisThread (Không thay đổi)
# ===============================================================
class DialogueSynthesisThread(QThread):
    progress_update = pyqtSignal(str)
    finished = pyqtSignal(str, int, str)
    error = pyqtSignal(str)

    def __init__(self, dialogue_data, params, options, output_path, parent=None):
        super().__init__(parent)
        self.dialogue_data = dialogue_data
        self.params = params
        self.options = options
        self.output_path = output_path
        self._stop_flag = False

    def stop(self):
        self._stop_flag = True

    def run(self):
        try:
            result_path, used_seed, srt_data = self._synthesize_dialogue_gpu_first()
            self.finished.emit(result_path, used_seed, srt_data)
        except Exception as e:
            tb = traceback.format_exc()
            self.error.emit(f"Lỗi hội thoại: {e}\n{tb}")
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _synthesize_dialogue_gpu_first(self):
        start_time = time.time()
        temp_dir = utils.create_temp_dir()
        sr = 24000
        srt_lines = []
        current_time_ms = 0
        wav_tensors = []

        lines = [
            (row.get("speaker", "NV"), row.get("text", "").strip())
            for row in self.dialogue_data if row.get("text", "").strip()
        ]
        if not lines:
            raise RuntimeError("Không có câu thoại hợp lệ.")

        self.progress_update.emit("🔹 GPU phase: tổng hợp toàn bộ hội thoại...")

        for i, (speaker, text) in enumerate(lines):
            if self._stop_flag: break
            success = False
            for attempt in range(1, 4):
                self.progress_update.emit(f"[GPU] {speaker}: '{text}' (thử {attempt}/3)")
                try:
                    with torch.inference_mode(), torch.cuda.amp.autocast(dtype=torch.float16):
                        wav_tensor, sr = engine.synthesize(
                            text=text,
                            audio_prompt_path=self.options.get("audio_prompt_path"),
                            temperature=self.params.get("temperature", 0.8),
                            exaggeration=self.params.get("exaggeration", 0.5),
                            cfg_weight=self.params.get("cfg_weight", 0.5),
                            seed=self.params.get("seed", 0),
                            language=self.params.get("language", "vi")
                        )
                    if wav_tensor is not None:
                        wav_tensors.append((speaker, text, wav_tensor))
                        success = True
                        break
                except Exception as e:
                    self.progress_update.emit(f"Lỗi synth: {e}")
                    time.sleep(1.0)
            if not success:
                self.progress_update.emit(f"[⚠️] Bỏ qua '{text}' (thất bại sau 3 lần).")

        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        self.progress_update.emit("✅ GPU phase hoàn tất — đang xử lý hậu kỳ...")

        wav_paths = []
        for i, (speaker, text, wav_tensor) in enumerate(wav_tensors):
            if self._stop_flag: break
            out_path = os.path.join(temp_dir, f"{i:04d}_{speaker}.wav")
            utils.save_audio_tensor_to_file(wav_tensor.cpu(), sr, out_path)
            wav_paths.append(out_path)

            dur_ms = utils.get_audio_duration_ms(out_path)
            start_ms = current_time_ms
            end_ms = current_time_ms + dur_ms
            current_time_ms += dur_ms
            srt_lines.append(utils.format_srt_line(i + 1, start_ms, end_ms, f"{speaker}: {text}"))

            self.progress_update.emit(f"Đã lưu {speaker} ({i+1}/{len(wav_tensors)})")

        final_audio = os.path.join(temp_dir, "final_dialogue.wav")
        utils.concat_audio_files_ffmpeg(wav_paths, final_audio)
        srt_path = os.path.splitext(self.output_path)[0] + ".srt"
        with open(srt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(srt_lines))
        utils.safe_move_file(final_audio, self.output_path)
        
        shutil.rmtree(temp_dir)
        
        total = time.time() - start_time
        used_seed = self.params.get("seed", 0)
        srt_data = "\n".join(srt_lines)
        self.progress_update.emit(f"✅ Hoàn tất hội thoại trong {total:.2f}s.")
        return self.output_path, used_seed, srt_data