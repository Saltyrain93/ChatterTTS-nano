# --- START OF FILE gui/widgets/options_panel.py ---

from PyQt5.QtWidgets import (QGroupBox, QVBoxLayout, QHBoxLayout, QCheckBox, QLabel, 
                             QSpinBox, QFrame, QComboBox)

class OptionsPanel(QGroupBox):
    def __init__(self, parent=None):
        super().__init__("Tùy chọn Xử lý & Chất lượng", parent)
        
        layout = QVBoxLayout(self)
        
        # --- Phần Tùy chọn Chất lượng & Tốc độ ---
        quality_group = QGroupBox("Kiểm soát Chất lượng (Whisper Check)")
        quality_layout = QVBoxLayout(quality_group)
        layout.addWidget(quality_group)

        self.bypass_checkbox = QCheckBox("Bỏ qua kiểm tra Whisper (Chế độ Nhanh)")
        self.bypass_checkbox.setToolTip(
            "Khi được chọn, chương trình sẽ không kiểm tra lại audio bằng Whisper.\n"
            "Tốc độ sẽ nhanh hơn nhiều nhưng có thể gặp lỗi phát âm."
        )
        self.bypass_checkbox.setChecked(False) # Mặc định là TẮT (ưu tiên chất lượng)
        quality_layout.addWidget(self.bypass_checkbox)

        # Layout cho các tùy chọn chi tiết của Whisper
        whisper_options_layout = QHBoxLayout()
        
        # Số lượng Candidates
        self.candidates_label = QLabel("Số lượng ứng viên/câu:")
        self.num_candidates_spinbox = QSpinBox()
        self.num_candidates_spinbox.setRange(1, 10)
        self.num_candidates_spinbox.setValue(3)
        self.num_candidates_spinbox.setToolTip("Tạo ra bao nhiêu phiên bản audio cho mỗi câu để chọn ra phiên bản tốt nhất.")
        
        whisper_options_layout.addWidget(self.candidates_label)
        whisper_options_layout.addWidget(self.num_candidates_spinbox)
        whisper_options_layout.addStretch(1)

        # Chọn model Whisper
        self.model_label = QLabel("Model Whisper:")
        self.whisper_model_combo = QComboBox()
        # Các model từ nhỏ đến lớn, cân bằng giữa tốc độ và độ chính xác
        self.whisper_model_combo.addItems(["tiny", "base", "small", "medium"])
        self.whisper_model_combo.setCurrentText("base")
        self.whisper_model_combo.setToolTip("Model Whisper được dùng để kiểm tra. 'tiny' nhanh nhất, 'medium' chính xác nhất.")
        
        whisper_options_layout.addWidget(self.model_label)
        whisper_options_layout.addWidget(self.whisper_model_combo)
        
        quality_layout.addLayout(whisper_options_layout)

        # --- Phần Xử lý Văn bản ---
        text_group = QGroupBox("Xử lý Văn bản")
        text_layout = QVBoxLayout(text_group)
        layout.addWidget(text_group)
        
        self.split_checkbox = QCheckBox("Tự động tách câu và chèn khoảng lặng (Bắt buộc để tạo SRT)")
        self.split_checkbox.setChecked(True)
        text_layout.addWidget(self.split_checkbox)
        
        silence_layout = QHBoxLayout()
        self.silence_label = QLabel("Khoảng lặng giữa các câu (ms):")
        self.silence_spinbox = QSpinBox()
        self.silence_spinbox.setRange(0, 10000)
        self.silence_spinbox.setValue(250)
        self.silence_spinbox.setSingleStep(50)
        silence_layout.addWidget(self.silence_label)
        silence_layout.addWidget(self.silence_spinbox)
        silence_layout.addStretch()
        text_layout.addLayout(silence_layout)
        
        srt_info_label = QLabel("<b>Ghi chú:</b> File .SRT sẽ được tự động tạo khi chế độ 'Tách câu' được bật.")
        srt_info_label.setWordWrap(True)
        text_layout.addWidget(srt_info_label)
        
        # Kết nối tín hiệu (signals)
        self.bypass_checkbox.toggled.connect(self.update_quality_widgets_state)
        self.split_checkbox.toggled.connect(self.silence_label.setEnabled)
        self.split_checkbox.toggled.connect(self.silence_spinbox.setEnabled)
        
        # Cập nhật trạng thái ban đầu
        self.update_quality_widgets_state(self.bypass_checkbox.isChecked())

    def update_quality_widgets_state(self, bypassed):
        """Bật/tắt các widget liên quan đến Whisper dựa trên checkbox bypass."""
        is_enabled = not bypassed
        self.candidates_label.setEnabled(is_enabled)
        self.num_candidates_spinbox.setEnabled(is_enabled)
        self.model_label.setEnabled(is_enabled)
        self.whisper_model_combo.setEnabled(is_enabled)

    def get_current_options(self):
        """Trả về một dict chứa tất cả các tùy chọn hiện tại từ panel."""
        is_split_enabled = self.split_checkbox.isChecked()
        is_bypassed = self.bypass_checkbox.isChecked()
        
        return {
            # Tùy chọn chất lượng
            'bypass_whisper_check': is_bypassed,
            'num_candidates': self.num_candidates_spinbox.value(),
            'whisper_model': self.whisper_model_combo.currentText(),
            
            # Tùy chọn xử lý văn bản
            'split_sentences': is_split_enabled,
            'silence_ms': self.silence_spinbox.value(),
            'generate_srt': is_split_enabled
        }

# --- END OF FILE ---