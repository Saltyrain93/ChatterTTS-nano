# File: gui.py (Phiên bản Hoàn chỉnh, Sửa lỗi và Nâng cấp)
import sys
import os
import subprocess
import logging
import time
import re
import tempfile
import random
from pathlib import Path
import numpy as np
import threading

# Import các thành phần PyQt5 cần thiết
from PyQt5.QtWidgets import (QApplication, QWidget, QLabel, QTextEdit,
                             QPushButton, QVBoxLayout, QHBoxLayout, QMessageBox,
                             QComboBox, QGroupBox, QRadioButton, QDialog, QLineEdit,
                             QFileDialog, QListWidget, QListWidgetItem, QSpinBox, QCheckBox)
from PyQt5.QtCore import QThread, pyqtSignal, QEvent, QUrl
from PyQt5.QtGui import QIcon

# --- KIỂM TRA VÀ IMPORT QT MULTIMEDIA ---
try:
    from PyQt5.QtMultimedia import QMediaPlayer, QMediaContent
    MULTIMEDIA_AVAILABLE = True
except ImportError:
    MULTIMEDIA_AVAILABLE = False

# Import các thành phần từ dự án của bạn
from config import config_manager, get_predefined_voices_path, get_reference_audio_path, get_output_path
import engine
import utils


# Cấu hình logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)


# --- CỬA SỔ CẤU HÌNH ---
class SettingsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Cấu hình")
        self.setMinimumWidth(500)
        self.current_output_path = get_output_path(ensure_absolute=True)
        layout = QVBoxLayout(self)
        group_box = QGroupBox("Thư mục lưu file mặc định")
        group_layout = QHBoxLayout()
        self.path_edit = QLineEdit(str(self.current_output_path))
        self.path_edit.setReadOnly(True)
        browse_button = QPushButton("Browse...")
        browse_button.clicked.connect(self.browse_folder)
        group_layout.addWidget(self.path_edit); group_layout.addWidget(browse_button)
        group_box.setLayout(group_layout); layout.addWidget(group_box)
        button_layout = QHBoxLayout()
        save_button = QPushButton("Lưu"); cancel_button = QPushButton("Hủy")
        button_layout.addStretch(); button_layout.addWidget(save_button); button_layout.addWidget(cancel_button)
        layout.addLayout(button_layout)
        save_button.clicked.connect(self.save_settings); cancel_button.clicked.connect(self.reject)

    def browse_folder(self):
        directory = QFileDialog.getExistingDirectory(self, "Chọn thư mục để lưu file", str(self.current_output_path))
        if directory: self.path_edit.setText(directory)

    def save_settings(self):
        new_path = self.path_edit.text()
        if not os.path.isdir(new_path): QMessageBox.warning(self, "Đường dẫn không hợp lệ", "Thư mục bạn chọn không tồn tại."); return
        config_manager.update_and_save({"paths": {"output": new_path}})
        QMessageBox.information(self, "Thành công", "Đã lưu cấu hình thư mục."); self.accept()


# --- LUỒNG TỔNG HỢP TTS ---
class TTSSynthesisThread(QThread):
    # <--- SỬA Ở ĐÂY: Signal finished giờ truyền cả seed đã sử dụng
    finished = pyqtSignal(str, int) 
    error = pyqtSignal(str)
    progress_update = pyqtSignal(str)

    def __init__(self, text, audio_prompt_path, temperature, exaggeration, cfg_weight, seed,
                 split_into_sentences, inter_sentence_silence_ms):
        super().__init__()
        self.text, self.audio_prompt_path = text, audio_prompt_path
        self.temperature, self.exaggeration = temperature, exaggeration
        self.cfg_weight, self.seed = cfg_weight, seed
        self.split_into_sentences = split_into_sentences
        self.inter_sentence_silence_ms = inter_sentence_silence_ms

    def _parse_text_for_silence(self, text):
        pattern = re.compile(r'(\[silence:\s*(\d+\.?\d*)\s*(ms|s)\])', re.IGNORECASE)
        parts = pattern.split(text); segments, i = [], 0
        while i < len(parts):
            if i % 4 == 0:
                if parts[i].strip(): segments.append(('text', parts[i].strip()))
            else:
                duration, unit = float(parts[i+1]), parts[i+2].lower()
                duration_ms = int(duration * 1000) if unit == 's' else int(duration)
                segments.append(('silence', duration_ms)); i += 3
            i += 1
        return segments
        
    def _run_ffmpeg_concat(self, file_list_path, output_path, temp_dir):
        self.progress_update.emit("Đang ghép file bằng FFmpeg...")
        command = ['ffmpeg', '-f', 'concat', '-safe', '0', '-i', file_list_path, '-c', 'copy', '-y', output_path]
        startupinfo = None
        if os.name == 'nt':
            startupinfo = subprocess.STARTUPINFO(); startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        result = subprocess.run(command, capture_output=True, text=True, cwd=temp_dir, startupinfo=startupinfo)
        if result.returncode != 0:
            logger.error(f"--- FFMPEG ERROR ---\n{result.stderr}\n--------------------")
            raise RuntimeError(f"FFmpeg thất bại. Xem chi tiết lỗi trong console.\n\nLỗi:\n{result.stderr}")

    def run(self):
        with tempfile.TemporaryDirectory(prefix="chatterbox-gui-") as temp_dir:
            try:
                engine_sr = engine.chatterbox_model.sr
                output_dir = get_output_path(ensure_absolute=True)
                output_dir.mkdir(parents=True, exist_ok=True)
                timestamp = time.strftime('%Y%m%d_%H%M%S')
                
                # <--- SỬA Ở ĐÂY: Thêm seed vào tên file để dễ dàng tái lập kết quả
                final_filename = f"tts_output_{timestamp}_seed_{self.seed}.wav"
                final_save_path = output_dir / final_filename

                if not self.split_into_sentences:
                    self.progress_update.emit("Đang tổng hợp (toàn bộ văn bản)...")
                    wav_tensor, _ = engine.synthesize(
                        text=self.text, audio_prompt_path=self.audio_prompt_path, temperature=self.temperature,
                        exaggeration=self.exaggeration, cfg_weight=self.cfg_weight, seed=self.seed)
                    if wav_tensor is None: self.error.emit("Engine failed to synthesize audio."); return
                    final_audio_np = wav_tensor.cpu().numpy().squeeze()
                    utils.save_audio_to_file(final_audio_np, engine_sr, str(final_save_path))
                else:
                    files_for_concat = []
                    
                    silence_filename = "silence_between.wav"
                    if self.inter_sentence_silence_ms > 0:
                        silence_np = np.zeros(int(engine_sr * self.inter_sentence_silence_ms / 1000.0), dtype=np.float32)
                        utils.save_audio_to_file(silence_np, engine_sr, os.path.join(temp_dir, silence_filename))

                    text_segments = self._parse_text_for_silence(self.text)
                    
                    all_tasks = []
                    for seg_type, seg_content in text_segments:
                        if seg_type == 'text':
                            sentences = utils.split_into_sentences(seg_content)
                            for i, sentence in enumerate(sentences):
                                all_tasks.append(('sentence', sentence))
                                if i < len(sentences) - 1 and self.inter_sentence_silence_ms > 0:
                                    all_tasks.append(('silence_auto', None))
                        elif seg_type == 'silence':
                            all_tasks.append(('silence_manual', seg_content))

                    total_tasks = len(all_tasks)
                    for i, (task_type, task_content) in enumerate(all_tasks):
                        self.progress_update.emit(f"Đang xử lý {i+1}/{total_tasks}...")
                        
                        if task_type == 'sentence':
                            # <--- SỬA Ở ĐÂY: Dùng seed=0 cho các câu riêng lẻ để giữ tính nhất quán, seed chính chỉ ảnh hưởng đến file tổng thể
                            wav_tensor, _ = engine.synthesize(
                                text=task_content, audio_prompt_path=self.audio_prompt_path, temperature=self.temperature,
                                exaggeration=self.exaggeration, cfg_weight=self.cfg_weight, seed=0)
                            
                            if wav_tensor is not None:
                                chunk_filename = f"{i:04d}_sent.wav"
                                audio_np = wav_tensor.cpu().numpy().squeeze()
                                utils.save_audio_to_file(audio_np, engine_sr, os.path.join(temp_dir, chunk_filename))
                                files_for_concat.append(chunk_filename)
                        
                        elif task_type == 'silence_auto':
                             files_for_concat.append(silence_filename)

                        elif task_type == 'silence_manual':
                            manual_silence_filename = f"{i:04d}_manual.wav"
                            manual_silence_np = np.zeros(int(engine_sr * task_content / 1000.0), dtype=np.float32)
                            utils.save_audio_to_file(manual_silence_np, engine_sr, os.path.join(temp_dir, manual_silence_filename))
                            files_for_concat.append(manual_silence_filename)
                    
                    if not files_for_concat: self.error.emit("Không tạo được audio nào."); return

                    file_list_path = os.path.join(temp_dir, "mylist.txt")
                    with open(file_list_path, 'w', encoding='utf-8') as f:
                        for filename in files_for_concat:
                            f.write(f"file '{filename}'\n")
                    
                    self._run_ffmpeg_concat(file_list_path, str(final_save_path), temp_dir)

                self.finished.emit(str(final_save_path), self.seed)

            except Exception as e:
                logger.error(f"Lỗi trong luồng TTS: {e}", exc_info=True); self.error.emit(str(e))


# --- GIAO DIỆN CHÍNH (GUI) ---
class TTSGUI(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Chatterbox TTS GUI")
        self.resize(550, 750)
        self.play_icon = self.style().standardIcon(getattr(self.style(), 'SP_MediaPlay'))
        self.stop_icon = self.style().standardIcon(getattr(self.style(), 'SP_MediaStop'))
        self.audio_player = None
        if MULTIMEDIA_AVAILABLE:
            self.audio_player = QMediaPlayer()
            self.audio_player.stateChanged.connect(self.on_player_state_changed)
            self.currently_playing_button = None; self.currently_playing_file = None
        else:
            logger.warning("PyQt5.QtMultimedia không khả dụng.")
        
        main_layout = QVBoxLayout(self)
        
        top_layout = QHBoxLayout()
        self.test_listen_button = QPushButton("Nghe thử Đoạn bôi đen")
        self.test_listen_button.setEnabled(False)
        self.test_listen_button.clicked.connect(self.start_test_listen)
        if not MULTIMEDIA_AVAILABLE: self.test_listen_button.setToolTip("Cần QtMultimedia để nghe thử")
        top_layout.addWidget(self.test_listen_button); top_layout.addStretch()
        self.settings_button = QPushButton("Cấu hình Thư mục Lưu")
        self.settings_button.clicked.connect(self.open_settings)
        top_layout.addWidget(self.settings_button); main_layout.addLayout(top_layout)

        main_layout.addWidget(QLabel("Nhập văn bản (Bôi đen để bật nút 'Nghe thử'):"))
        self.text_edit = QTextEdit(); self.text_edit.setPlaceholderText("Nhập văn bản...")
        self.text_edit.setFixedHeight(120); self.text_edit.selectionChanged.connect(self.on_selection_changed)
        main_layout.addWidget(self.text_edit)

        voice_group = QGroupBox("Chọn Giọng")
        voice_layout = QVBoxLayout(voice_group); main_layout.addWidget(voice_group)
        mode_layout = QHBoxLayout(); self.predefined_radio = QRadioButton("Giọng có sẵn")
        self.clone_radio = QRadioButton("Clone Giọng"); self.predefined_radio.setChecked(True)
        mode_layout.addWidget(self.predefined_radio); mode_layout.addWidget(self.clone_radio)
        voice_layout.addLayout(mode_layout); self.predefined_list = QListWidget()
        self.clone_list = QListWidget(); voice_layout.addWidget(self.predefined_list)
        voice_layout.addWidget(self.clone_list)

        concat_group = QGroupBox("Tùy chọn Xử lý Văn bản")
        concat_layout = QVBoxLayout(concat_group); main_layout.addWidget(concat_group)
        self.split_checkbox = QCheckBox("Tự động tách câu và chèn khoảng lặng")
        self.split_checkbox.setChecked(True); concat_layout.addWidget(self.split_checkbox)
        silence_layout = QHBoxLayout()
        self.silence_label = QLabel("Khoảng lặng giữa các câu (ms):")
        self.silence_spinbox = QSpinBox()
        self.silence_spinbox.setRange(0, 10000); self.silence_spinbox.setValue(250); self.silence_spinbox.setSingleStep(50)
        silence_layout.addWidget(self.silence_label); silence_layout.addWidget(self.silence_spinbox)
        silence_layout.addStretch(); concat_layout.addLayout(silence_layout)
        guide_label = QLabel("(Ghi chú: [silence:...] vẫn hoạt động khi chế độ này được bật)")
        guide_label.setWordWrap(True); concat_layout.addWidget(guide_label)
        self.split_checkbox.toggled.connect(self.silence_label.setEnabled)
        self.split_checkbox.toggled.connect(self.silence_spinbox.setEnabled)

        params_group = QGroupBox("Tham số Tổng hợp (áp dụng cho từng câu/đoạn)")
        params_layout = QVBoxLayout(params_group); main_layout.addWidget(params_group)
        self.temp_label = QLabel(f"Nhiệt độ (mặc định: {config_manager.get_float('generation_defaults.temperature')}):")
        self.temp_edit = QLineEdit(); params_layout.addWidget(self.temp_label); params_layout.addWidget(self.temp_edit)
        self.exaggeration_label = QLabel(f"Cường điệu (mặc định: {config_manager.get_float('generation_defaults.exaggeration')}):")
        self.exaggeration_edit = QLineEdit(); params_layout.addWidget(self.exaggeration_label); params_layout.addWidget(self.exaggeration_edit)
        self.seed_label = QLabel("Seed (0 là ngẫu nhiên):"); self.seed_edit = QLineEdit("0")
        params_layout.addWidget(self.seed_label); params_layout.addWidget(self.seed_edit)

        self.synthesize_button = QPushButton("Tổng hợp và Tự động Lưu")
        self.synthesize_button.setStyleSheet("QPushButton {font-size: 16px; padding: 10px;}")
        main_layout.addWidget(self.synthesize_button)

        self.synthesize_button.clicked.connect(self.start_synthesis)
        self.predefined_radio.toggled.connect(self.update_voice_mode_ui)
        self.populate_predefined_voices(); self.populate_clone_voices()
        self.update_voice_mode_ui(); self.load_tts_model()
        self.current_synthesis_thread = None

    def start_synthesis(self):
        if self.audio_player and self.audio_player.state() == QMediaPlayer.PlayingState: self.audio_player.stop()
        text = self.text_edit.toPlainText().strip()
        if not text: QMessageBox.warning(self, "Thiếu thông tin", "Vui lòng nhập văn bản."); return
        audio_prompt_full_path = self.get_current_voice_path()
        if not audio_prompt_full_path: QMessageBox.warning(self, "Lỗi", "Vui lòng chọn một giọng."); return
        params = self.get_current_params()
        if params is None: return
        
        temp, exag, user_seed_input = params
        if user_seed_input == 0:
            seed_to_use = random.randint(1, 2**32 - 1)
        else:
            seed_to_use = user_seed_input

        self.synthesize_button.setEnabled(False); self.synthesize_button.setText("Đang xử lý...")
        
        split_into_sentences = self.split_checkbox.isChecked()
        inter_sentence_silence_ms = self.silence_spinbox.value()

        self.current_synthesis_thread = TTSSynthesisThread(text, audio_prompt_full_path, temp, exag, 0.5, seed_to_use, 
                                                           split_into_sentences, inter_sentence_silence_ms)
        
        self.current_synthesis_thread.finished.connect(self.on_synthesis_finished)
        self.current_synthesis_thread.error.connect(self.on_synthesis_error)
        self.current_synthesis_thread.progress_update.connect(self.update_button_text)
        self.current_synthesis_thread.start()

    def on_selection_changed(self):
        cursor = self.text_edit.textCursor()
        is_enabled = cursor.hasSelection() and MULTIMEDIA_AVAILABLE and engine.MODEL_LOADED
        self.test_listen_button.setEnabled(is_enabled)
        
    def get_current_voice_path(self):
        if self.predefined_radio.isChecked(): item = self.predefined_list.currentItem()
        else: item = self.clone_list.currentItem()
        return item.data(1) if item and item.data(1) else None
        
    def get_current_params(self):
        try:
            temp = float(self.temp_edit.text() or config_manager.get_float('generation_defaults.temperature'))
            exag = float(self.exaggeration_edit.text() or config_manager.get_float('generation_defaults.exaggeration'))
            seed = int(self.seed_edit.text() or 0)
            return temp, exag, seed
        except ValueError: QMessageBox.warning(self, "Lỗi", "Tham số không hợp lệ."); return None
        
    def start_test_listen(self):
        cursor = self.text_edit.textCursor(); selected_text = cursor.selectedText().strip()
        if not selected_text: return
        voice_path = self.get_current_voice_path()
        if not voice_path: QMessageBox.warning(self, "Lỗi", "Vui lòng chọn một giọng."); return
        params = self.get_current_params()
        if params is None: return
        
        temp, exag, user_seed_input = params
        if user_seed_input == 0:
            seed_to_use = random.randint(1, 2**32 - 1)
        else:
            seed_to_use = user_seed_input

        self.test_listen_button.setText("Đang tạo..."); self.test_listen_button.setEnabled(False)
        
        # <--- SỬA Ở ĐÂY: Logic dọn dẹp file tạm để tránh lỗi
        temp_file_path = os.path.join(get_output_path(ensure_absolute=True), "_temp_listen.wav")
        try:
            if os.path.exists(temp_file_path):
                os.remove(temp_file_path)
        except OSError as e:
            logger.warning(f"Không thể xóa file tạm cũ '{temp_file_path}': {e}")
            # Vẫn tiếp tục, việc ghi đè có thể sẽ thành công
        # --- KẾT THÚC LOGIC DỌN DẸP ---

        def listen_task():
            try:
                wav_tensor, sr = engine.synthesize(text=selected_text, audio_prompt_path=voice_path, temperature=temp, exaggeration=exag, cfg_weight=0.5, seed=seed_to_use)
                if wav_tensor is None or sr is None: raise RuntimeError("Engine không tạo được audio.")
                audio_np = wav_tensor.cpu().numpy().squeeze()
                
                # Sử dụng lại biến temp_file_path đã định nghĩa ở trên
                utils.save_audio_to_file(audio_np, sr, temp_file_path)
                QApplication.instance().postEvent(self, QPlayRequestEvent(temp_file_path))
            except Exception as e:
                logger.error(f"Lỗi khi nghe thử: {e}", exc_info=True); QApplication.instance().postEvent(self, QErrorMessageEvent(f"Lỗi Nghe thử:\n{e}"))
            finally: QApplication.instance().postEvent(self, QTestFinishedEvent())
        threading.Thread(target=listen_task, daemon=True).start()
        
    def customEvent(self, event):
        if isinstance(event, QTestFinishedEvent): 
            self.test_listen_button.setText("Nghe thử Đoạn bôi đen")
            self.on_selection_changed()
        elif isinstance(event, QErrorMessageEvent): 
            QMessageBox.critical(self, event.title, event.message)
        elif isinstance(event, QPlayRequestEvent):
            if self.audio_player and self.audio_player.state() == QMediaPlayer.PlayingState: 
                self.audio_player.stop()

            # <--- SỬA Ở ĐÂY: SỬA LỖI CACHING CỦA QMEDIAPLAYER
            # Thêm một query string ngẫu nhiên vào URL để buộc QMediaPlayer tải lại file
            # thay vì phát phiên bản cũ từ bộ nhớ đệm.
            url = QUrl.fromLocalFile(event.file_path)
            url.setQuery(f"cachebuster={int(time.time() * 1000)}") # Dùng timestamp mili-giây

            self.audio_player.setMedia(QMediaContent(url)) # Sử dụng URL đã thêm tham số
            self.audio_player.play()
            
    def _create_voice_list_item(self, display_text, file_path, list_widget):
        item_widget = QWidget(); item_layout = QHBoxLayout(item_widget)
        item_layout.setContentsMargins(5, 2, 5, 2); label = QLabel(display_text); label.setWordWrap(True)
        play_button = QPushButton(); play_button.setIcon(self.play_icon); play_button.setFixedSize(28, 28)
        play_button.setToolTip("Nghe thử giọng mẫu (nhấn lại để dừng)")
        if not MULTIMEDIA_AVAILABLE: play_button.setEnabled(False); play_button.setToolTip("Cần QtMultimedia để nghe thử")
        else: play_button.clicked.connect(lambda checked, btn=play_button: self.play_sample(file_path, btn))
        item_layout.addWidget(label); item_layout.addStretch(); item_layout.addWidget(play_button)
        list_item = QListWidgetItem(list_widget); list_item.setSizeHint(item_widget.sizeHint())
        list_widget.addItem(list_item); list_widget.setItemWidget(list_item, item_widget); list_item.setData(1, file_path)
        
    def play_sample(self, file_path, button):
        if not self.audio_player: return
        if self.audio_player.state() == QMediaPlayer.PlayingState and self.currently_playing_file == file_path: self.audio_player.stop(); return
        if self.audio_player.state() == QMediaPlayer.PlayingState: self.audio_player.stop()
        if os.path.exists(file_path):
            self.currently_playing_button, self.currently_playing_file = button, file_path
            self.audio_player.setMedia(QMediaContent(QUrl.fromLocalFile(file_path)))
            button.setIcon(self.stop_icon); self.audio_player.play()
        else: QMessageBox.warning(self, "Lỗi", f"File không tồn tại: {file_path}")
        
    def on_player_state_changed(self, state):
        if state == QMediaPlayer.StoppedState:
            if self.currently_playing_button: self.currently_playing_button.setIcon(self.play_icon)
            self.currently_playing_button, self.currently_playing_file = None, None
            
    def open_settings(self): dialog = SettingsDialog(self); dialog.exec_()
    
    def load_tts_model(self):
        if not engine.MODEL_LOADED:
            logger.info("Đang tải model TTS..."); self.synthesize_button.setText("Đang tải model...")
            self.synthesize_button.setEnabled(False); QApplication.processEvents()
            if not engine.load_model(): QMessageBox.critical(self, "Lỗi", "Không thể tải model TTS."); sys.exit(1)
            logger.info("Model đã tải thành công."); self.synthesize_button.setText("Tổng hợp và Tự động Lưu")
            self.synthesize_button.setEnabled(True); self.on_selection_changed()
            
    def populate_predefined_voices(self):
        self.predefined_list.clear(); voices = engine.get_predefined_voices()
        path = get_predefined_voices_path(ensure_absolute=True)
        for v in voices: self._create_voice_list_item(v["display_name"], str(path / v["filename"]), self.predefined_list)
        if voices: self.predefined_list.setCurrentRow(0)
        
    def populate_clone_voices(self):
        self.clone_list.clear(); files = engine.get_valid_reference_files()
        path = get_reference_audio_path(ensure_absolute=True)
        if not files:
            item = QListWidgetItem("Không có file tham khảo"); item.setFlags(item.flags() & ~2)
            self.clone_list.addItem(item)
        else:
            for f in files: self._create_voice_list_item(f, str(path / f), self.clone_list)
            if files: self.clone_list.setCurrentRow(0)
            
    def update_voice_mode_ui(self):
        is_predefined = self.predefined_radio.isChecked()
        self.predefined_list.setVisible(is_predefined); self.clone_list.setVisible(not is_predefined)
        
    def update_button_text(self, text): self.synthesize_button.setText(text)
    
    # <--- SỬA Ở ĐÂY: Cập nhật hàm để nhận seed và hiển thị thông báo tốt hơn
    def on_synthesis_finished(self, saved_path, used_seed):
        self.synthesize_button.setEnabled(True); self.synthesize_button.setText("Tổng hợp và Tự động Lưu")
        try:
            if sys.platform == "win32": os.startfile(os.path.dirname(saved_path))
            elif sys.platform == "darwin": subprocess.run(["open", os.path.dirname(saved_path)])
            else: subprocess.run(["xdg-open", os.path.dirname(saved_path)])
        except Exception as e: logger.warning(f"Không thể tự động mở thư mục: {e}")
        
        info_text = (f"Đã lưu file âm thanh thành công!\n\n"
                     f"Seed đã sử dụng: {used_seed}\n"
                     f"Đường dẫn: {saved_path}")
        QMessageBox.information(self, "Thành công", info_text)
        
    def on_synthesis_error(self, message):
        self.synthesize_button.setEnabled(True); self.synthesize_button.setText("Tổng hợp và Tự động Lưu")
        QMessageBox.critical(self, "Lỗi Tổng hợp", message)

# --- CÁC LỚP SỰ KIỆN TÙY CHỈNH ---
class QTestFinishedEvent(QEvent):
    EVENT_TYPE = QEvent.Type(QEvent.User + 1)
    def __init__(self): super().__init__(self.EVENT_TYPE)
    
class QErrorMessageEvent(QEvent):
    EVENT_TYPE = QEvent.Type(QEvent.User + 2)
    def __init__(self, message, title="Lỗi"): super().__init__(self.EVENT_TYPE); self.message, self.title = message, title
    
class QPlayRequestEvent(QEvent):
    EVENT_TYPE = QEvent.Type(QEvent.User + 3)
    def __init__(self, file_path): super().__init__(self.EVENT_TYPE); self.file_path = file_path

# --- KIỂM TRA FFMPEG KHI KHỞI ĐỘNG ---
def check_ffmpeg():
    try:
        subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False

if __name__ == '__main__':
    app = QApplication(sys.argv)
    if not MULTIMEDIA_AVAILABLE:
        QMessageBox.critical(None, "Lỗi Thiếu Thành phần", "Không tìm thấy PyQt5.QtMultimedia. Tính năng nghe thử sẽ bị vô hiệu hóa.\n\nHãy thử cài đặt lại bằng: 'pip install PyQt5-Qt5'")
    
    if not check_ffmpeg():
        QMessageBox.critical(None, "Lỗi Thiếu FFmpeg", "Không tìm thấy FFmpeg trong PATH hệ thống.\n\nTính năng ghép nối các câu audio sẽ không hoạt động. Vui lòng cài đặt FFmpeg và thêm nó vào PATH.")

    gui = TTSGUI()
    gui.show()
    sys.exit(app.exec_())