import json
import logging
import re
import os
from functools import partial

from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QLineEdit, 
                             QMessageBox, QGroupBox, QScrollArea, QFrame, QComboBox, QTextEdit, 
                             QSpacerItem, QSizePolicy, QSpinBox, QFileDialog, QDialog)
from PyQt5.QtCore import Qt

from config import get_dialogue_profiles_path, get_reference_audio_path, get_output_path
from ..threads import DialogueSynthesisThread
from ..dialogs import AssignVoicesDialog
import utils

logger = logging.getLogger(__name__)

class DialogueLineWidget(QFrame):
    """Widget đại diện cho một dòng thoại trong kịch bản."""
    def __init__(self, line_number, voice_list, parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.StyledPanel)
        
        main_layout = QVBoxLayout(self)
        
        # Dòng 1: Số thứ tự và Tên nhân vật
        top_layout = QHBoxLayout()
        self.line_label = QLabel(f"Dòng {line_number}:")
        self.speaker_edit = QLineEdit()
        self.speaker_edit.setPlaceholderText("Tên nhân vật...")
        top_layout.addWidget(self.line_label)
        top_layout.addWidget(self.speaker_edit, 1) # Cho phép co giãn
        main_layout.addLayout(top_layout)

        # Dòng 2: Chọn giọng
        voice_layout = QHBoxLayout()
        voice_layout.addWidget(QLabel("Giọng:"))
        self.voice_combo = QComboBox()
        self.voice_combo.addItem("--- Chọn giọng ---", None)
        for display_name, file_path in voice_list:
            self.voice_combo.addItem(display_name, file_path)
        voice_layout.addWidget(self.voice_combo, 1)
        main_layout.addLayout(voice_layout)

        # Dòng 3: Nội dung
        main_layout.addWidget(QLabel("Nội dung:"))
        self.text_edit = QTextEdit()
        self.text_edit.setFixedHeight(80)
        main_layout.addWidget(self.text_edit)

        # Dòng 4: Nút điều khiển
        self.button_layout = QHBoxLayout()
        self.button_layout.addStretch()
        main_layout.addLayout(self.button_layout)
        
    def get_data(self):
        """Lấy dữ liệu từ widget."""
        speaker = self.speaker_edit.text().strip()
        voice_path = self.voice_combo.currentData()
        voice_name = self.voice_combo.currentText()
        text = self.text_edit.toPlainText().strip()
        return {
            "speaker": speaker,
            "voice_path": voice_path,
            "voice_name": voice_name,
            "text": text
        }

    def set_data(self, data):
        """Thiết lập dữ liệu cho widget."""
        self.speaker_edit.setText(data.get("speaker", ""))
        self.text_edit.setPlainText(data.get("text", ""))
        
        voice_path = data.get("voice_path")
        if voice_path:
            index = self.voice_combo.findData(voice_path)
            if index != -1:
                self.voice_combo.setCurrentIndex(index)
                return

        voice_name = data.get("voice_name")
        if voice_name:
            index = self.voice_combo.findText(voice_name)
            if index != -1:
                self.voice_combo.setCurrentIndex(index)
                return

        self.voice_combo.setCurrentIndex(0)

class DialogueTab(QWidget):
    """Tab để tạo kịch bản đối thoại nhiều nhân vật."""
    def __init__(self, voice_panel, params_panel, parent=None):
        super().__init__(parent)
        self.voice_panel_ref = voice_panel
        self.params_panel_ref = params_panel
        self.dialogue_lines = []
        self.profiles = {}
        self.synthesis_thread = None
        
        self._load_profiles()
        self._create_widgets()
        self._connect_signals()
        
        if not self.dialogue_lines:
            self.add_dialogue_line() # Thêm một dòng thoại ban đầu
        self.update_profiles_combo()

    def _create_widgets(self):
        main_layout = QVBoxLayout(self)
        
        # --- Khu vực Profile và Tải kịch bản ---
        top_group = QGroupBox("Tùy chọn Nâng cao")
        top_group_layout = QVBoxLayout(top_group)
        main_layout.addWidget(top_group)

        # --- Khu vực Profile ---
        profile_group = QGroupBox("Quản lý Profile Nhân vật")
        profile_layout = QVBoxLayout(profile_group)
        
        load_layout = QHBoxLayout()
        load_layout.addWidget(QLabel("Chọn Profile:"))
        self.profiles_combo = QComboBox()
        load_layout.addWidget(self.profiles_combo)
        self.apply_profile_button = QPushButton("Áp dụng")
        self.delete_profile_button = QPushButton("Xóa")
        load_layout.addWidget(self.apply_profile_button)
        load_layout.addWidget(self.delete_profile_button)
        profile_layout.addLayout(load_layout)
        
        save_layout = QHBoxLayout()
        self.new_profile_name_edit = QLineEdit()
        self.new_profile_name_edit.setPlaceholderText("Nhập tên profile mới...")
        self.save_profile_button = QPushButton("Lưu Profile Hiện tại")
        save_layout.addWidget(self.new_profile_name_edit, 1)
        save_layout.addWidget(self.save_profile_button)
        profile_layout.addLayout(save_layout)
        top_group_layout.addWidget(profile_group)

        # --- Khu vực Tải kịch bản ---
        script_group = QGroupBox("Tải Kịch bản từ File")
        script_layout = QVBoxLayout(script_group)
        self.load_script_button = QPushButton("Tải Kịch bản từ File (.txt, .docx)...")
        script_layout.addWidget(self.load_script_button)
        script_layout.addWidget(QLabel("Định dạng: 'Tên nhân vật: Lời thoại'"))
        top_group_layout.addWidget(script_group)

        # --- Khu vực cuộn cho các dòng thoại ---
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_content_widget = QWidget()
        self.scroll_layout = QVBoxLayout(scroll_content_widget)
        self.scroll_layout.setAlignment(Qt.AlignTop)
        scroll_area.setWidget(scroll_content_widget)
        main_layout.addWidget(scroll_area, 1)

        # --- Khu vực điều khiển và tạo audio ---
        bottom_group = QGroupBox("Điều khiển và Tổng hợp")
        bottom_layout = QVBoxLayout(bottom_group)
        
        controls_layout = QHBoxLayout()
        controls_layout.addWidget(QLabel("Khoảng lặng giữa các đoạn (ms):"))
        self.silence_spinbox = QSpinBox()
        self.silence_spinbox.setRange(0, 10000)
        self.silence_spinbox.setValue(250)
        self.silence_spinbox.setSingleStep(50)
        controls_layout.addWidget(self.silence_spinbox)
        controls_layout.addStretch()

        # --- Thêm dòng vào vị trí ---
        controls_layout.addWidget(QLabel("Thêm sau dòng số:"))
        self.insert_line_edit = QLineEdit()
        self.insert_line_edit.setPlaceholderText("#")
        self.insert_line_edit.setFixedWidth(40)
        controls_layout.addWidget(self.insert_line_edit)

        self.add_line_button = QPushButton("Thêm Dòng thoại")
        controls_layout.addWidget(self.add_line_button)
        bottom_layout.addLayout(controls_layout)

        self.synthesize_dialogue_button = QPushButton("Tạo Audio Đối thoại")
        self.synthesize_dialogue_button.setStyleSheet("QPushButton {font-size: 16px; padding: 10px;}")
        bottom_layout.addWidget(self.synthesize_dialogue_button)
        main_layout.addWidget(bottom_group)

    def _connect_signals(self):
        self.add_line_button.clicked.connect(self.handle_add_line)
        self.save_profile_button.clicked.connect(self.save_profile)
        self.apply_profile_button.clicked.connect(self.apply_profile)
        self.delete_profile_button.clicked.connect(self.delete_profile)
        self.synthesize_dialogue_button.clicked.connect(self.start_dialogue_synthesis)
        self.load_script_button.clicked.connect(self.load_script_from_file)

    def _create_line_buttons(self, line_widget):
        """Tạo các nút điều khiển cho một dòng thoại."""
        # Xóa các nút cũ trước khi thêm mới
        for i in reversed(range(line_widget.button_layout.count())): 
            item = line_widget.button_layout.itemAt(i)
            if item.widget():
                item.widget().setParent(None)
            elif item.spacerItem():
                 line_widget.button_layout.removeItem(item)


        delete_button = QPushButton("Xóa")
        up_button = QPushButton("↑")
        down_button = QPushButton("↓")
        
        line_widget.button_layout.addWidget(up_button)
        line_widget.button_layout.addWidget(down_button)
        line_widget.button_layout.addStretch()
        line_widget.button_layout.addWidget(delete_button)

        delete_button.clicked.connect(partial(self.remove_dialogue_line, line_widget))
        up_button.clicked.connect(partial(self.move_line, line_widget, -1))
        down_button.clicked.connect(partial(self.move_line, line_widget, 1))

    def handle_add_line(self):
        """Xử lý việc thêm dòng mới, có thể chèn vào giữa."""
        pos_str = self.insert_line_edit.text().strip()
        insert_at = len(self.dialogue_lines) # Mặc định là thêm vào cuối
        if pos_str:
            try:
                pos = int(pos_str)
                if 1 <= pos <= len(self.dialogue_lines):
                    insert_at = pos
                else:
                    QMessageBox.warning(self, "Vị trí không hợp lệ", f"Vui lòng nhập số từ 1 đến {len(self.dialogue_lines)}.")
                    return
            except ValueError:
                QMessageBox.warning(self, "Lỗi", "Vui lòng nhập một số hợp lệ.")
                return
        
        self.add_dialogue_line(insert_at=insert_at)
        self.insert_line_edit.clear()

    def add_dialogue_line(self, data=None, insert_at=None):
        """Thêm một dòng thoại mới, có thể chèn vào vị trí cụ thể."""
        if insert_at is None:
            insert_at = len(self.dialogue_lines)
            
        voice_list = self.voice_panel_ref.get_clone_voice_list()
        
        line_widget = DialogueLineWidget(insert_at + 1, voice_list)
        
        self.scroll_layout.insertWidget(insert_at, line_widget)
        self.dialogue_lines.insert(insert_at, line_widget)
        
        if data:
            line_widget.set_data(data)
            
        self._create_line_buttons(line_widget)
        self.update_line_numbers()
        return line_widget
        
    def remove_dialogue_line(self, line_widget):
        if len(self.dialogue_lines) > 1:
            try:
                self.dialogue_lines.remove(line_widget)
                line_widget.setParent(None)
                self.update_line_numbers()
            except ValueError:
                 logger.warning("Attempted to remove a line widget that was already removed.")
        else:
            QMessageBox.warning(self, "Không thể xóa", "Phải có ít nhất một dòng thoại.")

    def move_line(self, line_widget, direction):
        try:
            index = self.dialogue_lines.index(line_widget)
            new_index = index + direction
            if 0 <= new_index < len(self.dialogue_lines):
                # Di chuyển trong danh sách
                self.dialogue_lines.pop(index)
                self.dialogue_lines.insert(new_index, line_widget)
                # Di chuyển trong layout
                self.scroll_layout.removeWidget(line_widget)
                self.scroll_layout.insertWidget(new_index, line_widget)
                self.update_line_numbers()
        except ValueError:
            logger.error("Attempted to move a non-existent line widget.")

    def update_line_numbers(self):
        for i, line_widget in enumerate(self.dialogue_lines):
            line_widget.line_label.setText(f"Dòng {i+1}:")

    # --- Tải kịch bản Logic ---
    def load_script_from_file(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Chọn file kịch bản", "", "Text & Word Files (*.txt *.docx)"
        )
        if not filepath:
            return

        try:
            if filepath.lower().endswith(".docx"):
                content = utils.read_docx_file(filepath)
            else:
                content = utils.read_txt_file(filepath)
            
            parsed_lines, characters = self._parse_script(content)
            if not parsed_lines:
                QMessageBox.information(self, "Thông báo", "Không tìm thấy dòng thoại nào hợp lệ trong file.")
                return
            
            # Mở dialog gán giọng
            voice_list = self.voice_panel_ref.get_clone_voice_list()
            dialog = AssignVoicesDialog(characters, voice_list, self)
            
            if dialog.exec_() == QDialog.Accepted:
                assignments = dialog.get_assignments()
                self._populate_dialogue_from_script(parsed_lines, assignments)

        except Exception as e:
            QMessageBox.critical(self, "Lỗi đọc file", f"Đã xảy ra lỗi: {e}")
            logger.error(f"Failed to load script from {filepath}: {e}", exc_info=True)

    def _parse_script(self, content):
        """Phân tích nội dung kịch bản thành các dòng thoại và danh sách nhân vật."""
        lines = []
        characters = set()
        pattern = re.compile(r'^\s*([^:]+?)\s*:\s*(.*)')
        
        for line in content.splitlines():
            line = line.strip()
            if not line:
                continue
            
            match = pattern.match(line)
            if match:
                speaker, text = match.group(1).strip(), match.group(2).strip()
                if speaker and text:
                    lines.append({"speaker": speaker, "text": text})
                    characters.add(speaker)
            elif lines:
                lines[-1]["text"] += "\n" + line
        
        return lines, characters




    # Thêm hàm này vào trong lớp DialogueTab, ngay trước hàm _populate_dialogue_from_script

    def _clear_all_dialogue_lines(self):
        """Xóa tất cả các dòng thoại hiện có khỏi giao diện và danh sách."""
        # Lặp ngược để tránh lỗi index khi xóa
        for line_widget in reversed(self.dialogue_lines):
            self.dialogue_lines.remove(line_widget)
            line_widget.setParent(None) # Quan trọng: xóa widget khỏi layout
            line_widget.deleteLater()   # Lên lịch xóa an toàn trong PyQt

        
    # Thay thế hoàn toàn hàm cũ bằng hàm này
    def _populate_dialogue_from_script(self, parsed_lines, assignments):
        """Xóa các dòng thoại cũ và điền các dòng thoại mới từ kịch bản."""
        # Bước 1: Gọi hàm dọn dẹp mới, an toàn và triệt để
        self._clear_all_dialogue_lines()
        
        # Bước 2: Thêm các dòng mới từ kịch bản đã phân tích
        for line_data in parsed_lines:
            speaker = line_data['speaker']
            text = line_data['text']
            voice_path = assignments.get(speaker)
            
            # Tạo một dòng mới với dữ liệu tương ứng
            new_line = self.add_dialogue_line()
            new_line.set_data({
                "speaker": speaker,
                "text": text,
                "voice_path": voice_path
            })
        
        # Bước 3: Nếu kịch bản rỗng, đảm bảo có ít nhất một dòng trống
        if not self.dialogue_lines:
            self.add_dialogue_line()
    # --- Profile Logic ---
    def _load_profiles(self):
        path = get_dialogue_profiles_path(ensure_absolute=True)
        if path.exists():
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    self.profiles = json.load(f)
            except (json.JSONDecodeError, IOError) as e:
                logger.error(f"Could not load dialogue profiles: {e}")
                self.profiles = {}
        else:
            self.profiles = {}

    def _save_profiles(self):
        path = get_dialogue_profiles_path(ensure_absolute=True)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(self.profiles, f, indent=4, ensure_ascii=False)
        except IOError as e:
            QMessageBox.critical(self, "Lỗi", f"Không thể lưu file profile: {e}")
            logger.error(f"Could not save dialogue profiles: {e}")

    def update_profiles_combo(self):
        self.profiles_combo.clear()
        if not self.profiles:
            self.profiles_combo.addItem("Không có profile nào")
            self.profiles_combo.setEnabled(False)
            self.apply_profile_button.setEnabled(False)
            self.delete_profile_button.setEnabled(False)
        else:
            self.profiles_combo.addItems(sorted(self.profiles.keys()))
            self.profiles_combo.setEnabled(True)
            self.apply_profile_button.setEnabled(True)
            self.delete_profile_button.setEnabled(True)

    def save_profile(self):
        profile_name = self.new_profile_name_edit.text().strip()
        if not profile_name:
            QMessageBox.warning(self, "Thiếu tên", "Vui lòng nhập tên cho profile mới.")
            return

        current_mapping = {}
        for line in self.dialogue_lines:
            data = line.get_data()
            speaker = data['speaker']
            voice_path = data['voice_path']
            if speaker and voice_path:
                current_mapping[speaker] = os.path.basename(voice_path)
        
        if not current_mapping:
            QMessageBox.information(self, "Thông tin", "Không có nhân vật nào được gán giọng nói để lưu.")
            return

        self.profiles[profile_name] = current_mapping
        self._save_profiles()
        self.update_profiles_combo()
        self.profiles_combo.setCurrentText(profile_name)
        self.new_profile_name_edit.clear()
        QMessageBox.information(self, "Thành công", f"Đã lưu profile '{profile_name}'.")

    def apply_profile(self):
        profile_name = self.profiles_combo.currentText()
        if not profile_name or profile_name not in self.profiles:
            return
        
        profile_map = self.profiles[profile_name]
        reference_dir = str(get_reference_audio_path(ensure_absolute=True))

        for line in self.dialogue_lines:
            data = line.get_data()
            speaker = data['speaker']
            if speaker in profile_map:
                voice_filename = profile_map[speaker]
                full_voice_path = os.path.join(reference_dir, voice_filename)
                
                line.set_data({
                    "speaker": speaker,
                    "text": data['text'],
                    "voice_path": full_voice_path
                })

    def delete_profile(self):
        profile_name = self.profiles_combo.currentText()
        if not profile_name or profile_name not in self.profiles:
            return

        reply = QMessageBox.question(self, "Xác nhận xóa", f"Bạn có chắc muốn xóa profile '{profile_name}'?", 
                                     QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        
        if reply == QMessageBox.Yes:
            del self.profiles[profile_name]
            self._save_profiles()
            self.update_profiles_combo()
            QMessageBox.information(self, "Đã xóa", f"Đã xóa profile '{profile_name}'.")

    # --- Synthesis Logic ---
    def start_dialogue_synthesis(self):
        dialogue_data = []
        for i, line in enumerate(self.dialogue_lines):
            data = line.get_data()
            if not data['text']:
                continue
            if not data['speaker'] or not data['voice_path']:
                QMessageBox.warning(self, "Thiếu thông tin", f"Dòng {i+1} thiếu Tên nhân vật hoặc Giọng nói.")
                return
            dialogue_data.append(data)
        
        if not dialogue_data:
            QMessageBox.warning(self, "Lỗi", "Không có nội dung để tổng hợp.")
            return

        global_params = self.params_panel_ref.get_current_params()
        if global_params is None:
            return

        output_dir = str(get_output_path(ensure_absolute=True))
        default_filename = "dialogue_output.wav"
        filepath, _ = QFileDialog.getSaveFileName(self, "Lưu file audio đối thoại", 
                                                os.path.join(output_dir, default_filename), 
                                                "WAV Files (*.wav)")
        if not filepath:
            return

        options = {
            "dialogue_silence_ms": self.silence_spinbox.value(),
            "output_path": filepath
        }
        
        self.synthesize_dialogue_button.setText("Đang xử lý...")
        self.synthesize_dialogue_button.setEnabled(False)

        self.synthesis_thread = DialogueSynthesisThread(dialogue_data, global_params, options)
        self.synthesis_thread.finished.connect(self.on_dialogue_finished)
        self.synthesis_thread.error.connect(self.on_dialogue_error)
        self.synthesis_thread.progress_update.connect(lambda text: self.synthesize_dialogue_button.setText(text))
        self.synthesis_thread.start()

    def on_dialogue_finished(self, saved_path):
        self.synthesize_dialogue_button.setText("Tạo Audio Đối thoại")
        self.synthesize_dialogue_button.setEnabled(True)
        QMessageBox.information(self, "Thành công", f"Đã tạo file đối thoại thành công!\nLưu tại: {saved_path}")
        utils.open_folder(os.path.dirname(saved_path))

    def on_dialogue_error(self, message):
        self.synthesize_dialogue_button.setText("Tạo Audio Đối thoại")
        self.synthesize_dialogue_button.setEnabled(True)
        QMessageBox.critical(self, "Lỗi Tổng hợp Đối thoại", message)
