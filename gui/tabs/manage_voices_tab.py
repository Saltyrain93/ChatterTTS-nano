# File: gui/tabs/manage_voices_tab.py
import os
import shutil
import logging
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, 
                             QLineEdit, QFileDialog, QMessageBox, QGroupBox, QSpacerItem, QSizePolicy)
from config import get_reference_audio_path

logger = logging.getLogger(__name__)

class ManageVoicesTab(QWidget):
    """Tab để thêm giọng nói mới vào thư mục clone (reference)."""
    def __init__(self, voice_panel, parent=None):
        super().__init__(parent)
        # Tham chiếu đến voice_panel để có thể gọi hàm làm mới danh sách
        self.voice_panel_ref = voice_panel
        
        self._create_widgets()
        self._connect_signals()
    
    def _create_widgets(self):
        main_layout = QVBoxLayout(self)
        
        group_box = QGroupBox("Thêm Giọng mẫu mới để Clone")
        group_layout = QVBoxLayout(group_box)
        main_layout.addWidget(group_box)
        
        # Dòng chọn file
        file_layout = QHBoxLayout()
        self.file_path_edit = QLineEdit()
        self.file_path_edit.setPlaceholderText("Đường dẫn file audio...")
        self.file_path_edit.setReadOnly(True)
        browse_button = QPushButton("Chọn File Audio...")
        file_layout.addWidget(self.file_path_edit)
        file_layout.addWidget(browse_button)
        group_layout.addLayout(file_layout)
        
        # Dòng nhập tên
        name_layout = QHBoxLayout()
        name_layout.addWidget(QLabel("Tên Giọng (để lưu file):"))
        self.voice_name_edit = QLineEdit()
        name_layout.addWidget(self.voice_name_edit)
        group_layout.addLayout(name_layout)
        
        # Nút Thêm
        self.add_voice_button = QPushButton("Thêm Giọng vào Thư viện Clone")
        self.add_voice_button.setEnabled(False)
        group_layout.addWidget(self.add_voice_button)
        
        # Thêm khoảng trống để đẩy group box lên trên
        main_layout.addSpacerItem(QSpacerItem(20, 40, QSizePolicy.Minimum, QSizePolicy.Expanding))

        # Lưu lại để kết nối signals
        self.browse_button = browse_button
    
    def _connect_signals(self):
        self.browse_button.clicked.connect(self.browse_audio_file)
        self.voice_name_edit.textChanged.connect(self.update_button_state)
        self.add_voice_button.clicked.connect(self.add_voice)

    def browse_audio_file(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn file audio mẫu",
            os.path.expanduser("~"), # Mở ở thư mục home
            "Audio Files (*.wav *.mp3)"
        )
        if filepath:
            self.file_path_edit.setText(filepath)
            # Tự động điền tên file (không có extension) vào ô tên giọng
            basename = os.path.basename(filepath)
            voice_name, _ = os.path.splitext(basename)
            self.voice_name_edit.setText(voice_name)
        self.update_button_state()
        
    def update_button_state(self):
        has_path = bool(self.file_path_edit.text())
        has_name = bool(self.voice_name_edit.text().strip())
        self.add_voice_button.setEnabled(has_path and has_name)

    def add_voice(self):
        source_path = self.file_path_edit.text()
        voice_name = self.voice_name_edit.text().strip()
        
        if not os.path.exists(source_path):
            QMessageBox.critical(self, "Lỗi", "File nguồn không tồn tại.")
            return

        # Lấy đuôi file từ file gốc
        _, ext = os.path.splitext(source_path)
        
        # Tạo tên file mới an toàn
        # (Giả sử bạn có hàm sanitize_filename trong utils.py)
        import utils
        safe_filename = utils.sanitize_filename(voice_name) + ext.lower()
        
        destination_dir = get_reference_audio_path(ensure_absolute=True)
        destination_dir.mkdir(parents=True, exist_ok=True)
        destination_path = destination_dir / safe_filename
        
        if destination_path.exists():
            reply = QMessageBox.question(
                self, "File đã tồn tại",
                f"Một file tên '{safe_filename}' đã tồn tại. Bạn có muốn ghi đè không?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No
            )
            if reply == QMessageBox.No:
                return

        try:
            shutil.copy2(source_path, destination_path)
            QMessageBox.information(
                self, "Thành công",
                f"Đã thêm giọng '{voice_name}' thành công!\n"
                f"Đã lưu tại: {destination_path}"
            )
            logger.info(f"Copied new reference voice from {source_path} to {destination_path}")
            
            # Làm mới danh sách giọng clone
            self.voice_panel_ref.populate_clone_voices()
            
            # Xóa các ô nhập liệu
            self.file_path_edit.clear()
            self.voice_name_edit.clear()
            
        except Exception as e:
            QMessageBox.critical(self, "Lỗi", f"Không thể sao chép file. Lỗi: {e}")
            logger.error(f"Failed to copy reference voice: {e}", exc_info=True)