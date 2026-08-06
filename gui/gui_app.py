

# --- START OF FILE gui/gui_app.py ---

import sys
import os
import threading
import logging
from PyQt5.QtWidgets import (QApplication, QWidget, QPushButton, QVBoxLayout, QHBoxLayout, 
                             QMessageBox, QTabWidget, QFileDialog)

# Import các thành phần đã được module hóa
from .dialogs import SettingsDialog, ReportDialog
from .threads import TTSSynthesisThread, run_test_listen_task
from .events import QTestFinishedEvent, QErrorMessageEvent, QPlayRequestEvent
from .player import AudioPlayer, MULTIMEDIA_AVAILABLE
from .tabs.main_tab import MainTab
from .tabs.manage_voices_tab import ManageVoicesTab
from .tabs.dialogue_tab import DialogueTab

import engine
import utils

# --- MỚI: Kiểm tra các thư viện tùy chọn ---
try:
    import srt
    SRT_AVAILABLE = True
except ImportError:
    SRT_AVAILABLE = False
    srt = None

# Thiết lập logging
logger = logging.getLogger(__name__)

class ChatterboxGUI(QWidget):
    def __init__(self):
        super().__init__()
        self.audio_player = AudioPlayer()
        self.current_synthesis_thread = None
        self.last_generated_srt_data = None # --- MỚI: Lưu dữ liệu srt

        self.setWindowTitle("Chatterbox TTS GUI v2")
        self.resize(600, 850)

        if not MULTIMEDIA_AVAILABLE:
            QMessageBox.critical(self, "Lỗi Thiếu Thành phần",
                                 "Không tìm thấy PyQt5.QtMultimedia. Tính năng nghe thử sẽ bị vô hiệu hóa.")
        
        if not utils.docx:
             logger.warning("Thư viện 'python-docx' chưa được cài đặt. Chức năng đọc file .docx sẽ bị vô hiệu hóa.")
        if not SRT_AVAILABLE:
             logger.warning("Thư viện 'srt' chưa được cài đặt. Chức năng tạo/xuất file .srt sẽ bị vô hiệu hóa.")


        self._create_widgets()
        self._connect_signals()
        
        self.load_tts_model()

    def _create_widgets(self):
        main_layout = QVBoxLayout(self)

        top_layout = QHBoxLayout()
        self.test_listen_button = QPushButton("Nghe thử Đoạn bôi đen")
        self.test_listen_button.setEnabled(False)
        if not MULTIMEDIA_AVAILABLE:
            self.test_listen_button.setToolTip("Cần QtMultimedia để nghe thử")
        
        self.settings_button = QPushButton("Cấu hình Thư mục Lưu")
        top_layout.addWidget(self.test_listen_button)
        top_layout.addStretch()
        top_layout.addWidget(self.settings_button)
        main_layout.addLayout(top_layout)
        
        self.tab_widget = QTabWidget()
        main_layout.addWidget(self.tab_widget)
        
        self.main_tab = MainTab(self.audio_player)
        self.manage_voices_tab = ManageVoicesTab(self.main_tab.voice_panel)
        self.dialogue_tab = DialogueTab(self.main_tab.voice_panel, self.main_tab.params_panel)        

        self.tab_widget.addTab(self.main_tab, "Tổng hợp Đơn giản")
        self.tab_widget.addTab(self.manage_voices_tab, "Quản lý Giọng Clone")
        self.tab_widget.addTab(self.dialogue_tab, "Tạo Đối thoại")

        main_tab_widgets = self.main_tab.get_widgets()
        self.text_edit = main_tab_widgets["text_edit"]
        self.voice_panel = main_tab_widgets["voice_panel"]
        self.options_panel = main_tab_widgets["options_panel"]
        self.params_panel = main_tab_widgets["params_panel"]
        self.synthesize_button = main_tab_widgets["synthesize_button"]
        
        # --- MỚI: Lấy các nút mới từ MainTab ---
        self.load_file_button = main_tab_widgets["load_file_button"]
        self.check_duplicates_button = main_tab_widgets["check_duplicates_button"]
        self.export_srt_button = main_tab_widgets["export_srt_button"]

    def _connect_signals(self):
        self.settings_button.clicked.connect(lambda: SettingsDialog(self).exec_())
        self.text_edit.selectionChanged.connect(self.on_selection_changed)
        self.test_listen_button.clicked.connect(self.start_test_listen)
        self.synthesize_button.clicked.connect(self.start_synthesis)
        self.tab_widget.currentChanged.connect(self.on_tab_changed)
        
        # --- MỚI: Kết nối tín hiệu cho các nút mới ---
        self.load_file_button.clicked.connect(self._browse_and_load_file)
        self.check_duplicates_button.clicked.connect(self._check_for_duplicates)
        self.export_srt_button.clicked.connect(self._export_srt_file)

    def on_tab_changed(self, index):
        is_main_tab_active = self.tab_widget.currentWidget() == self.main_tab
        self.test_listen_button.setVisible(is_main_tab_active)
        if is_main_tab_active:
            self.on_selection_changed()

    # --- MỚI: Các hàm xử lý cho nút mới ---
    def _browse_and_load_file(self):
        file_filter = "Text and Word files (*.txt *.docx)" if utils.docx else "Text files (*.txt)"
        filepath, _ = QFileDialog.getOpenFileName(self, "Chọn file văn bản", "", file_filter)
        
        if not filepath:
            return
            
        try:
            if filepath.lower().endswith(".docx"):
                content = utils.read_docx_file(filepath)
            else:
                content = utils.read_txt_file(filepath)
            
            self.text_edit.setPlainText(content)
            QMessageBox.information(self, "Thành công", f"Đã tải nội dung từ file:\n{os.path.basename(filepath)}")
        except ImportError as e:
             QMessageBox.critical(self, "Lỗi thư viện", str(e))
        except Exception as e:
            QMessageBox.critical(self, "Lỗi đọc file", str(e))
            logger.error(f"Lỗi khi đọc file {filepath}", exc_info=True)

    def _check_for_duplicates(self):
        content = self.text_edit.toPlainText()
        if not content.strip():
            QMessageBox.information(self, "Không có nội dung", "Vùng nhập văn bản đang trống.")
            return

        lines = content.splitlines()
        line_map = {}
        for i, line in enumerate(lines):
            normalized_line = line.strip()
            if not normalized_line:
                continue
            if normalized_line not in line_map:
                line_map[normalized_line] = []
            line_map[normalized_line].append(i + 1)
        
        duplicates = {k: v for k, v in line_map.items() if len(v) > 1}
        
        if not duplicates:
            QMessageBox.information(self, "Kiểm tra Hoàn tất", "Không tìm thấy dòng nào trùng lặp.")
            return

        report = "Các dòng sau đây được tìm thấy nhiều lần:\n\n"
        for text, line_numbers in duplicates.items():
            report += f'"{text}"\n   - Xuất hiện ở các dòng: {", ".join(map(str, line_numbers))}\n\n'
        
        dialog = ReportDialog("Báo cáo Trùng lặp", report, self)
        dialog.exec_()
        
    def _export_srt_file(self):
        if not self.last_generated_srt_data:
            QMessageBox.warning(self, "Không có dữ liệu", "Không có dữ liệu SRT để xuất. Hãy tổng hợp audio với tùy chọn 'Tách câu' trước.")
            return
        if not SRT_AVAILABLE:
            QMessageBox.critical(self, "Thiếu thư viện", "Vui lòng cài đặt thư viện 'srt' để thực hiện chức năng này (pip install srt).")
            return

        output_path, _ = QFileDialog.getSaveFileName(self, "Lưu file SRT", "", "SubRip Subtitle files (*.srt)")
        if not output_path:
            return
            
        try:
            srt_content = srt.compose(self.last_generated_srt_data)
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(srt_content)
            QMessageBox.information(self, "Thành công", f"Đã xuất file SRT thành công!\nĐã lưu tại: {output_path}")
        except Exception as e:
            QMessageBox.critical(self, "Lỗi khi xuất SRT", str(e))
            logger.error(f"Lỗi khi xuất SRT ra file {output_path}", exc_info=True)

    def on_selection_changed(self):
        is_main_tab_active = self.tab_widget.currentWidget() == self.main_tab
        if not is_main_tab_active:
            self.test_listen_button.setEnabled(False)
            return

        cursor = self.text_edit.textCursor()
        is_enabled = cursor.hasSelection() and MULTIMEDIA_AVAILABLE and engine.MODEL_LOADED
        self.test_listen_button.setEnabled(is_enabled)

    def load_tts_model(self):
        if not engine.MODEL_LOADED:
            self.synthesize_button.setText("Đang tải model...")
            self.synthesize_button.setEnabled(False)
            QApplication.processEvents()
            
            if not engine.load_model():
                QMessageBox.critical(self, "Lỗi nghiêm trọng", "Không thể tải model TTS. Ứng dụng sẽ thoát.")
                sys.exit(1)
            
            self.synthesize_button.setText("Tổng hợp và Tự động Lưu")
            self.synthesize_button.setEnabled(True)
            self.on_selection_changed()


    def start_synthesis(self):
        # Dừng bất kỳ audio nào đang phát trước khi bắt đầu
        self.audio_player.stop()
        
        # Reset dữ liệu SRT từ lần chạy trước (nếu có)
        self.last_generated_srt_data = None
        self.export_srt_button.setEnabled(False)
        
        # 1. Thu thập dữ liệu từ các panel giao diện
        text = self.text_edit.toPlainText().strip()
        if not text:
            QMessageBox.warning(self, "Thiếu thông tin", "Vui lòng nhập văn bản.")
            return

        voice_path = self.voice_panel.get_current_voice_path()
        if not voice_path:
            QMessageBox.warning(self, "Lỗi", "Vui lòng chọn một giọng.")
            return

        # Lấy dictionary các tham số (temperature, seed, v.v.)
        params = self.params_panel.get_current_params()
        if params is None:
            # Hàm get_current_params đã tự hiển thị lỗi, ta chỉ cần thoát
            return

        # Lấy dictionary các tùy chọn (bypass_whisper, num_candidates, v.v.)
        options = self.options_panel.get_current_options()

        # 2. Cập nhật trạng thái giao diện để báo hiệu đang xử lý
        self.synthesize_button.setEnabled(False)
        self.synthesize_button.setText("Đang xử lý...")
        
        # 3. Khởi tạo luồng xử lý và truyền các dictionary vào
        self.current_synthesis_thread = TTSSynthesisThread(
            text=text, 
            audio_prompt_path=voice_path,
            params=params,   # <-- Truyền toàn bộ dict params
            options=options  # <-- Truyền toàn bộ dict options
        )
        
        # 4. Kết nối các tín hiệu (signals) để nhận kết quả từ luồng
        self.current_synthesis_thread.finished.connect(self.on_synthesis_finished)
        self.current_synthesis_thread.error.connect(self.on_synthesis_error)
        self.current_synthesis_thread.progress_update.connect(self.update_button_text)
        
        # 5. Bắt đầu chạy luồng trong nền
        self.current_synthesis_thread.start()

    def start_synthesis(self):
        # Dừng bất kỳ audio nào đang phát trước khi bắt đầu
        self.audio_player.stop()
        
        # Reset dữ liệu SRT từ lần chạy trước (nếu có)
        self.last_generated_srt_data = None
        self.export_srt_button.setEnabled(False)
        
        # 1. Thu thập dữ liệu từ các panel giao diện
        text = self.text_edit.toPlainText().strip()
        if not text:
            QMessageBox.warning(self, "Thiếu thông tin", "Vui lòng nhập văn bản.")
            return

        voice_path = self.voice_panel.get_current_voice_path()
        if not voice_path:
            QMessageBox.warning(self, "Lỗi", "Vui lòng chọn một giọng.")
            return

        params = self.params_panel.get_current_params()
        if params is None:
            return

        options = self.options_panel.get_current_options()

        # 2. Cập nhật trạng thái giao diện để báo hiệu đang xử lý
        self.synthesize_button.setEnabled(False)
        self.synthesize_button.setText("Đang xử lý...")
        
        # 3. Khởi tạo luồng xử lý (CÁCH GỌI NÀY GIỜ ĐÃ KHỚP VỚI __init__ MỚI)
        self.current_synthesis_thread = TTSSynthesisThread(
            text=text, 
            audio_prompt_path=voice_path,
            params=params,
            options=options
        )
        
        # 4. Kết nối các tín hiệu (signals) để nhận kết quả từ luồng
        self.current_synthesis_thread.finished.connect(self.on_synthesis_finished)
        self.current_synthesis_thread.error.connect(self.on_synthesis_error)
        self.current_synthesis_thread.progress_update.connect(self.update_button_text)
        
        # 5. Bắt đầu chạy luồng trong nền
        self.current_synthesis_thread.start()

    # --- FIX: Viết lại hoàn toàn để tương thích với threads.py mới ---
    def start_test_listen(self):
        cursor = self.text_edit.textCursor()
        selected_text = cursor.selectedText().strip()
        if not selected_text: return
        
        voice_path = self.voice_panel.get_current_voice_path()
        if not voice_path:
            QMessageBox.warning(self, "Lỗi", "Vui lòng chọn một giọng.")
            return

        params = self.params_panel.get_current_params()
        if params is None: return

        self.test_listen_button.setText("Đang tạo...")
        self.test_listen_button.setEnabled(False)

        # Định nghĩa một hàm nhỏ để chạy trong thread
        def task():
            # Gọi trực tiếp hàm từ module threads
            file_path, error_msg = run_test_listen_task(selected_text, voice_path, params)
            
            # Gửi sự kiện trở lại luồng chính của GUI
            if file_path:
                QApplication.postEvent(self, QPlayRequestEvent(file_path))
            elif error_msg:
                QApplication.postEvent(self, QErrorMessageEvent(f"Lỗi Nghe thử:\n{error_msg}"))
            
            QApplication.postEvent(self, QTestFinishedEvent())

        # Chạy hàm task trong một luồng riêng để không làm treo GUI
        threading.Thread(target=task, daemon=True).start()
    
    def customEvent(self, event):
        if isinstance(event, QTestFinishedEvent): 
            self.test_listen_button.setText("Nghe thử Đoạn bôi đen")
            self.on_selection_changed()
        elif isinstance(event, QErrorMessageEvent): 
            QMessageBox.critical(self, event.title, event.message)
        elif isinstance(event, QPlayRequestEvent):
            self.audio_player.play_file(event.file_path, use_cache_buster=True)
            
    def update_button_text(self, text):
        self.synthesize_button.setText(text)

    def on_synthesis_finished(self, saved_path, used_seed, srt_data):
        self.synthesize_button.setEnabled(True)
        self.synthesize_button.setText("Tổng hợp và Tự động Lưu")
        
        self.last_generated_srt_data = srt_data # Lưu ý: srt_data giờ là một chuỗi string
        if srt_data:
            self.export_srt_button.setEnabled(True)
            QMessageBox.information(self, "Gợi ý", "Đã tạo dữ liệu SRT thành công.\nBạn có thể nhấn nút 'Xuất file .SRT' để lưu lại.")
        
        utils.open_folder(os.path.dirname(saved_path))
        
        info_text = (f"Đã lưu file âm thanh thành công!\n\n"
                     f"Seed đã sử dụng: {used_seed}\n"
                     f"Đường dẫn: {saved_path}")
        QMessageBox.information(self, "Thành công", info_text)
        
    def on_synthesis_error(self, message):
        self.synthesize_button.setEnabled(True)
        self.synthesize_button.setText("Tổng hợp và Tự động Lưu")
        QMessageBox.critical(self, "Lỗi Tổng hợp", message)

    def closeEvent(self, event):
        self.audio_player.stop()
        event.accept()
