import os
import re
import time
import shutil
import random
import logging
import tempfile
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtWidgets import QApplication

# --- FIX: Thêm import timedelta từ thư viện datetime ---
from datetime import timedelta

# --- MỚI: Thêm import srt với kiểm tra ---
try:
    import srt
    SRT_AVAILABLE = True
except ImportError:
    SRT_AVAILABLE = False
    srt = None # Đặt thành None để tránh lỗi NameError

# Import các thành phần cần thiết
import engine
import utils # Đảm bảo utils được import
from config import get_output_path
from .events import QTestFinishedEvent, QErrorMessageEvent, QPlayRequestEvent

logger = logging.getLogger(__name__)

class TTSSynthesisThread(QThread):
    # Tín hiệu trả về: đường dẫn file, seed đã dùng, dữ liệu srt (có thể là None)
    finished = pyqtSignal(str, int, object)
    error = pyqtSignal(str)
    progress_update = pyqtSignal(str)

    def __init__(self, text, audio_prompt_path, params, options):
        super().__init__()
        self.text = text
        self.audio_prompt_path = audio_prompt_path
        self.params = params
        self.options = options
        self.user_seed_input = self.params.get('seed', 0)
        self.final_seed_used = self.user_seed_input

    def run(self):
        """
        Hàm chính thực thi trong luồng (phiên bản đã được sửa lỗi logic SRT).
        """
        # Xử lý việc chọn seed ngẫu nhiên nếu người dùng nhập 0
        if self.user_seed_input == 0:
            self.final_seed_used = random.randint(1, 2**32 - 1)
        else:
            self.final_seed_used = self.user_seed_input
        
        # Cập nhật lại seed trong dictionary params để đảm bảo nó được truyền đi chính xác
        self.params['seed'] = self.final_seed_used

        try:
            output_dir = get_output_path(ensure_absolute=True)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            timestamp = time.strftime('%Y%m%d_%H%M%S')
            base_filename = f"tts_{timestamp}_seed{self.final_seed_used}"
            
            # Kiểm tra xem người dùng có muốn tách câu và tạo SRT không
            should_split_sentences = self.options.get('split_sentences', False)

            if should_split_sentences:
                # --- KỊCH BẢN 1: TÁCH CÂU VÀ TẠO SRT ---
                if not SRT_AVAILABLE:
                    raise ImportError("Vui lòng cài đặt thư viện 'srt' (pip install srt) để sử dụng tính năng này.")
                if not utils.check_ffmpeg():
                    raise FileNotFoundError("Không tìm thấy FFmpeg. Cần có FFmpeg để ghép các file audio khi tách câu.")

                final_save_path = output_dir / f"{base_filename}_srt.wav"
                
                # Gọi hàm chuyên dụng để tạo SRT
                srt_data = self._synthesize_with_srt_generation(engine.S3GEN_SR, str(final_save_path))

                # Gửi tín hiệu hoàn thành với dữ liệu SRT
                self.finished.emit(str(final_save_path), self.final_seed_used, srt_data)

            else:
                # --- KỊCH BẢN 2: TỔNG HỢP THÔNG THƯỜNG (KHÔNG TÁCH CÂU) ---
                final_save_path = output_dir / f"{base_filename}.wav"
                
                # Gọi hàm "nhạc trưởng" trong engine
                full_audio_tensor, sample_rate = engine.synthesize_with_validation(
                    full_text=self.text,
                    audio_prompt_path=self.audio_prompt_path,
                    params=self.params,
                    options=self.options,
                    progress_callback=self.progress_update.emit
                )

                if full_audio_tensor is None:
                    raise RuntimeError("Quá trình tổng hợp không tạo ra được audio.")
                
                # --- Giai đoạn hậu kỳ (Post-processing) ---
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False, dir=get_output_path()) as tmp_file:
                    temp_wav_path = tmp_file.name
                
                try:
                    utils.save_audio_tensor_to_file(full_audio_tensor, sample_rate, temp_wav_path)
                    processed_path = temp_wav_path

                    if self.options.get('use_pyrnnoise', False):
                        self.progress_update.emit("Đang khử nhiễu...")
                        processed_path = utils.apply_pyrnnoise(processed_path)
                    
                    # Di chuyển file cuối cùng
                    shutil.move(processed_path, final_save_path)
                finally:
                    # Dọn dẹp file tạm
                    if os.path.exists(temp_wav_path):
                        os.unlink(temp_wav_path)
                    # Dọn dẹp các file trung gian có thể được tạo ra bởi hậu kỳ
                    if processed_path != temp_wav_path and os.path.exists(processed_path):
                         os.unlink(processed_path)


                # Gửi tín hiệu hoàn thành với srt_data là None
                self.finished.emit(str(final_save_path), self.final_seed_used, None)

        except Exception as e:
            logger.error(f"Lỗi trong luồng TTS: {e}", exc_info=True)
            self.error.emit(f"Đã xảy ra lỗi:\n{e}")

    def _synthesize_with_srt_generation(self, engine_sr, final_output_path):
        """Tổng hợp audio và đồng thời tạo dữ liệu SRT."""
        srt_subtitles = []
        current_timeline_ms = 0.0

        original_sentences = utils.split_into_sentences(self.text)
        total_tasks = len(original_sentences)

        if not total_tasks:
            raise ValueError("Không tìm thấy câu nào hợp lệ trong văn bản.")
            
        # Tạo thư mục tạm để chứa các file audio nhỏ
        with tempfile.TemporaryDirectory(prefix="chatterbox-srt-") as temp_dir:
            files_for_concat = []
            for i, sentence in enumerate(original_sentences):
                self.progress_update.emit(f"Đang xử lý câu {i+1}/{total_tasks} (chế độ SRT)...")
                
                sentence_strip = sentence.strip()
                if not sentence_strip:
                    continue

                max_retries = 3
                wav_tensor, sr = None, None

                for attempt in range(1, max_retries + 1):
                    try:
                        self.progress_update.emit(
                            f"Đang xử lý câu {i+1}/{total_tasks} (lần thử {attempt}/{max_retries})..."
                        )
                        wav_tensor, sr = engine.synthesize(
                            text=sentence_strip,
                            audio_prompt_path=self.audio_prompt_path, 
                            temperature=self.params.get('temperature', 0.8),
                            exaggeration=self.params.get('exaggeration', 0.5), 
                            cfg_weight=self.params.get('cfg_weight', 0.5), 
                            seed=self.final_seed_used,
                            language=self.params.get('language', 'en')
                        )

                        if wav_tensor is not None:
                            break  # ✅ Thành công → thoát retry loop
                        else:
                            logger.warning(f"Lần thử {attempt}/{max_retries} thất bại cho câu: {sentence_strip}")
                            time.sleep(1.5)  # nghỉ 1.5s để GPU release VRAM

                    except Exception as e:
                        logger.error(f"Lỗi khi synth câu (lần {attempt}/{max_retries}): {e}", exc_info=True)
                        time.sleep(1.5)

                if wav_tensor is None:
                    # ❌ Sau 3 lần vẫn fail → tạo khoảng im lặng
                    logger.warning(f"Không thể tạo audio cho câu '{sentence_strip}' sau {max_retries} lần thử.")
                    silence_duration_ms = 1000
                    silence_np = np.zeros(int(engine_sr * silence_duration_ms / 1000.0), dtype=np.float32)
                    silence_path = os.path.join(temp_dir, f"{i:04d}_silence.wav")
                    utils.save_audio_to_file(silence_np, engine_sr, silence_path)
                    files_for_concat.append(os.path.basename(silence_path))
                    current_timeline_ms += silence_duration_ms
                    continue

                audio_np = wav_tensor.cpu().numpy().squeeze()
                duration_ms = (len(audio_np) / engine_sr) * 1000.0
                
                chunk_filename = f"{i:04d}_sent.wav"
                chunk_filepath = os.path.join(temp_dir, chunk_filename)
                utils.save_audio_to_file(audio_np, engine_sr, chunk_filepath)
                files_for_concat.append(chunk_filename)
                
                start_td = timedelta(milliseconds=current_timeline_ms)
                end_td = timedelta(milliseconds=current_timeline_ms + duration_ms)
                
                subtitle = srt.Subtitle(index=i + 1, start=start_td, end=end_td, content=sentence_strip)
                srt_subtitles.append(subtitle)
                
                current_timeline_ms += duration_ms

            if not files_for_concat:
                raise RuntimeError("Không tạo được file audio nào từ các câu đã cho.")

            file_list_path = os.path.join(temp_dir, "mylist.txt")
            with open(file_list_path, 'w', encoding='utf-8') as f:
                for filename in files_for_concat:
                    # Đường dẫn tương đối cho FFmpeg trong thư mục tạm
                    f.write(f"file '{filename}'\n")
            
            self.progress_update.emit("Đang ghép các file...")
            utils.run_ffmpeg_concat(os.path.basename(file_list_path), final_output_path, temp_dir)
            
        return srt_subtitles

# --- HÀM NÀY ĐƯỢC GIỮ NGUYÊN TỪ FILE GỐC CỦA BẠN ---
def run_test_listen_task(gui_instance, text, voice_path, params):
    output_folder = get_output_path(ensure_absolute=True)
    temp_file_path_1x = output_folder / "_temp_listen_1x.wav"
    final_temp_file_path = output_folder / "_temp_listen_final.wav"

    try:
        if temp_file_path_1x.exists(): temp_file_path_1x.unlink()
        if final_temp_file_path.exists(): final_temp_file_path.unlink()

        seed_to_use = params['seed']
        if seed_to_use == 0:
            seed_to_use = random.randint(1, 2**32 - 1)
        
        wav_tensor, sr = engine.synthesize(
            text=text, audio_prompt_path=voice_path, temperature=params['temperature'],
            exaggeration=params['exaggeration'], cfg_weight=params['cfg_weight'], seed=seed_to_use)
            
        if wav_tensor is None or sr is None:
            raise RuntimeError("Engine không tạo được audio.")
        
        audio_np = wav_tensor.cpu().numpy().squeeze()
        utils.save_audio_to_file(audio_np, sr, str(temp_file_path_1x))

        speed = params['speed']
        if speed == 1.0:
            shutil.copy(str(temp_file_path_1x), str(final_temp_file_path))
        else:
            utils.run_ffmpeg_speed_change(str(temp_file_path_1x), str(final_temp_file_path), speed, str(output_folder))

        QApplication.instance().postEvent(gui_instance, QPlayRequestEvent(str(final_temp_file_path)))

    except Exception as e:
        logger.error(f"Lỗi khi nghe thử: {e}", exc_info=True)
        QApplication.instance().postEvent(gui_instance, QErrorMessageEvent(f"Lỗi Nghe thử:\n{e}"))
    finally:
        QApplication.instance().postEvent(gui_instance, QTestFinishedEvent())

# --- CLASS NÀY ĐƯỢC GIỮ NGUYÊN TỪ FILE GỐC CỦA BẠN ---
class DialogueSynthesisThread(QThread):
    finished = pyqtSignal(str)
    error = pyqtSignal(str)
    progress_update = pyqtSignal(str)

    def __init__(self, dialogue_data, global_params, options, parent=None):
        super().__init__(parent)
        self.dialogue_data = dialogue_data
        self.global_params = global_params
        self.options = options
    
    # Lưu ý: Hàm run() cho class này chưa được định nghĩa trong file bạn cung cấp,
    # nhưng tôi vẫn giữ nguyên cấu trúc class để đảm bảo tính toàn vẹn.