

import random
from PyQt5.QtWidgets import QGroupBox, QVBoxLayout, QLabel, QLineEdit, QDoubleSpinBox, QMessageBox
from config import config_manager

class ParamsPanel(QGroupBox):
    def __init__(self, parent=None):
        super().__init__("Tham số Tổng hợp (áp dụng cho từng câu/đoạn)", parent)

        layout = QVBoxLayout(self)
        
        default_temp = config_manager.get_float('generation_defaults.temperature')
        self.temp_label = QLabel(f"Nhiệt độ (mặc định: {default_temp}):")
        self.temp_edit = QLineEdit(str(default_temp))
        layout.addWidget(self.temp_label)
        layout.addWidget(self.temp_edit)
        
        default_exag = config_manager.get_float('generation_defaults.exaggeration')
        self.exaggeration_label = QLabel(f"Cường điệu (mặc định: {default_exag}):")
        self.exaggeration_edit = QLineEdit(str(default_exag))
        layout.addWidget(self.exaggeration_label)
        layout.addWidget(self.exaggeration_edit)
        
        # --- THÊM CFG WEIGHT ---
        default_cfg = config_manager.get_float('generation_defaults.cfg_weight', 0.5)
        self.cfg_weight_label = QLabel(f"CFG Weight (mặc định: {default_cfg}):")
        self.cfg_weight_edit = QLineEdit(str(default_cfg))
        layout.addWidget(self.cfg_weight_label)
        layout.addWidget(self.cfg_weight_edit)
        # --- KẾT THÚC THÊM ---

        self.speed_label = QLabel("Tốc độ nói (mặc định: 1.0):")
        self.speed_spinbox = QDoubleSpinBox()
        self.speed_spinbox.setRange(0.5, 3.0)
        self.speed_spinbox.setValue(1.0)
        self.speed_spinbox.setSingleStep(0.05)
        layout.addWidget(self.speed_label)
        layout.addWidget(self.speed_spinbox)

        self.seed_label = QLabel("Seed (0 là ngẫu nhiên):")
        self.seed_edit = QLineEdit("0")
        layout.addWidget(self.seed_label)
        layout.addWidget(self.seed_edit)

    def get_current_params(self):
        """Lấy và xác thực các tham số từ UI. Trả về dict hoặc None nếu lỗi."""
        try:
            temp = float(self.temp_edit.text())
            exag = float(self.exaggeration_edit.text())
            cfg = float(self.cfg_weight_edit.text()) # <-- Lấy giá trị CFG
            speed = self.speed_spinbox.value()
            seed = int(self.seed_edit.text())
            
            return {
                'temperature': temp,
                'exaggeration': exag,
                'cfg_weight': cfg, # <-- Thêm vào dictionary
                'speed': speed,
                'seed': seed
            }
        except ValueError:
            QMessageBox.warning(self, "Lỗi Tham số", "Giá trị Nhiệt độ, Cường điệu, CFG Weight hoặc Seed không hợp lệ. Vui lòng nhập số.")
            return None