# --- START OF FILE gui/tabs/main_tab.py ---

from PyQt5.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QTextEdit, QScrollArea
from ..widgets.voice_panel import VoicePanel
from ..widgets.options_panel import OptionsPanel
from ..widgets.params_panel import ParamsPanel

class MainTab(QWidget):
    """Tab chính chứa các chức năng tổng hợp văn bản đơn giản."""
    def __init__(self, audio_player, parent=None):
        super().__init__(parent)
        
        self._create_widgets(audio_player)

    def _create_widgets(self, audio_player):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 10, 0, 0)

        # --- PHẦN 1: KHU VỰC CỐ ĐỊNH Ở TRÊN ---
        # Các công cụ văn bản
        text_tools_layout = QHBoxLayout()
        self.load_file_button = QPushButton("Tải file (.txt, .docx)")
        self.check_duplicates_button = QPushButton("Kiểm tra Trùng lặp")
        self.export_srt_button = QPushButton("Xuất file .SRT")
        self.export_srt_button.setEnabled(False)
        self.export_srt_button.setToolTip("Nút này sẽ được bật sau khi bạn tổng hợp audio với tùy chọn 'Tạo file .SRT'.")
        
        text_tools_layout.addWidget(self.load_file_button)
        text_tools_layout.addWidget(self.check_duplicates_button)
        text_tools_layout.addStretch()
        text_tools_layout.addWidget(self.export_srt_button)
        main_layout.addLayout(text_tools_layout)

        # Ô nhập văn bản
        main_layout.addWidget(QLabel("Nhập văn bản (Bôi đen để bật nút 'Nghe thử'):"))
        
        # --- MỚI: Thêm các nút Paralinguistic Tags ---
        tags_layout = QHBoxLayout()
        tags_layout.setContentsMargins(0, 0, 0, 5)
        paralinguistic_tags = ["[clear throat]", "[sigh]", "[shush]", "[cough]", "[groan]", "[sniff]", "[gasp]", "[chuckle]", "[laugh]"]
        for tag in paralinguistic_tags:
            btn = QPushButton(tag)
            btn.setStyleSheet("padding: 3px; font-size: 11px;")
            btn.setToolTip(f"Chèn thẻ {tag}")
            btn.clicked.connect(lambda checked, t=tag: self.insert_tag(t))
            tags_layout.addWidget(btn)
        tags_layout.addStretch()
        main_layout.addLayout(tags_layout)

        self.text_edit = QTextEdit()
        self.text_edit.setPlaceholderText("Nhập văn bản tại đây hoặc tải từ file...")
        self.text_edit.setMinimumHeight(120) # Đặt chiều cao tối thiểu
        self.text_edit.setMaximumHeight(200) # Đặt chiều cao tối đa để không chiếm quá nhiều không gian
        main_layout.addWidget(self.text_edit)

        # --- PHẦN 2: KHU VỰC CUỘN CHO CÁC PANEL TÙY CHỌN ---
        # Tạo một QScrollArea
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True) # Rất quan trọng!

        # Tạo một widget container để chứa tất cả các panel
        scroll_content_widget = QWidget()
        scroll_layout = QVBoxLayout(scroll_content_widget)

        # Tạo các panel module hóa
        self.voice_panel = VoicePanel(audio_player)
        self.options_panel = OptionsPanel()
        self.params_panel = ParamsPanel()
        
        # Thêm các panel vào BÊN TRONG layout của widget container
        scroll_layout.addWidget(self.voice_panel)
        scroll_layout.addWidget(self.options_panel)
        scroll_layout.addWidget(self.params_panel)
        scroll_layout.addStretch() # Đẩy các panel lên trên

        # Đặt widget container vào bên trong QScrollArea
        scroll_area.setWidget(scroll_content_widget)

        # Thêm QScrollArea vào layout chính
        # Stretch factor (1) để khu vực cuộn chiếm hết không gian thừa theo chiều dọc
        main_layout.addWidget(scroll_area, 1)

        # --- PHẦN 3: KHU VỰC CỐ ĐỊNH Ở DƯỚI ---
        # Nút tổng hợp chính
        self.synthesize_button = QPushButton("Tổng hợp và Tự động Lưu")
        self.synthesize_button.setStyleSheet("QPushButton {font-size: 16px; padding: 10px;}")
        main_layout.addWidget(self.synthesize_button)

    def get_widgets(self):
        """Trả về các widget quan trọng để cửa sổ chính có thể truy cập."""
        return {
            "text_edit": self.text_edit,
            "voice_panel": self.voice_panel,
            "options_panel": self.options_panel,
            "params_panel": self.params_panel,
            "synthesize_button": self.synthesize_button,
            "load_file_button": self.load_file_button,
            "check_duplicates_button": self.check_duplicates_button,
            "export_srt_button": self.export_srt_button
        }

    def insert_tag(self, tag):
        """Chèn paralinguistic tag vào vị trí con trỏ hiện tại trong text edit."""
        self.text_edit.insertPlainText(tag + " ")
        self.text_edit.setFocus()

# --- END OF FILE ---