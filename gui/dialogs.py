# --- START OF FILE gui/dialogs.py ---

from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel, 
                             QPushButton, QMessageBox, QComboBox, QDialogButtonBox,
                             QScrollArea, QWidget, QTextEdit, QFileDialog, QLineEdit, QGroupBox)
import os
from config import config_manager, get_output_path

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
        
        group_layout.addWidget(self.path_edit)
        group_layout.addWidget(browse_button)
        group_box.setLayout(group_layout)
        
        layout.addWidget(group_box)
        
        # Nút Lưu và Hủy
        button_layout = QHBoxLayout()
        save_button = QPushButton("Lưu")
        cancel_button = QPushButton("Hủy")
        button_layout.addStretch()
        button_layout.addWidget(save_button)
        button_layout.addWidget(cancel_button)
        layout.addLayout(button_layout)
        
        save_button.clicked.connect(self.save_settings)
        cancel_button.clicked.connect(self.reject)

    def browse_folder(self):
        directory = QFileDialog.getExistingDirectory(self, "Chọn thư mục để lưu file", str(self.current_output_path))
        if directory:
            self.path_edit.setText(directory)

    def save_settings(self):
        new_path = self.path_edit.text()
        if not os.path.isdir(new_path):
            QMessageBox.warning(self, "Đường dẫn không hợp lệ", "Thư mục bạn chọn không tồn tại.")
            return
            
        config_manager.update_and_save({"paths": {"output": new_path}})
        QMessageBox.information(self, "Thành công", "Đã lưu cấu hình thư mục.")
        self.accept()

class AssignVoicesDialog(QDialog):
    """Cửa sổ dialog để người dùng gán giọng cho các nhân vật từ kịch bản."""
    def __init__(self, characters, voice_list, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Gán Giọng cho Nhân vật")
        self.setMinimumWidth(400)
        
        self.characters = characters
        self.voice_list = voice_list
        self.mapping = {} # Lưu trữ các combobox

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Vui lòng gán một giọng nói cho mỗi nhân vật được tìm thấy:"))
        
        # Tạo khu vực cuộn nếu có nhiều nhân vật
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll_content = QWidget()
        form_layout = QVBoxLayout(scroll_content)
        
        for char in sorted(self.characters):
            row = QHBoxLayout()
            row.addWidget(QLabel(f"{char}:"))
            combo = QComboBox()
            combo.addItem("--- Chọn giọng ---", None)
            for display_name, file_path in self.voice_list:
                combo.addItem(display_name, file_path)
            
            self.mapping[char] = combo
            row.addWidget(combo)
            form_layout.addLayout(row)
            
        scroll.setWidget(scroll_content)
        layout.addWidget(scroll)

        # Nút OK và Cancel
        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)
    
    def get_assignments(self):
        """Trả về một dict map từ tên nhân vật sang đường dẫn file giọng nói."""
        assignments = {}
        for char, combo in self.mapping.items():
            assignments[char] = combo.currentData() # currentData() trả về voice_path
        return assignments

# --- MỚI: Dialog để hiển thị báo cáo chi tiết ---
class ReportDialog(QDialog):
    """Một cửa sổ dialog đơn giản để hiển thị nội dung văn bản dài (báo cáo)."""
    def __init__(self, title, content, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumSize(600, 450)
        
        layout = QVBoxLayout(self)
        
        text_area = QTextEdit()
        text_area.setReadOnly(True)
        text_area.setText(content)
        
        button_box = QDialogButtonBox(QDialogButtonBox.Ok)
        button_box.accepted.connect(self.accept)
        
        layout.addWidget(text_area)
        layout.addWidget(button_box)