import sys
from PyQt5.QtWidgets import QApplication, QMessageBox

# Import các thành phần cần thiết từ các module đã tách
from gui.gui_app import ChatterboxGUI
import utils  # utils chứa hàm check_ffmpeg mới

# --- KIỂM TRA FFMPEG VÀ QT MULTIMEDIA KHI KHỞI ĐỘNG ---
def initial_checks():
    """Thực hiện kiểm tra các dependency quan trọng trước khi chạy GUI."""
    # Kiểm tra QtMultimedia được thực hiện bên trong gui_app.py
    if not utils.check_ffmpeg():
        msg_box = QMessageBox()
        msg_box.setIcon(QMessageBox.Critical)
        msg_box.setText("Lỗi Thiếu FFmpeg")
        msg_box.setInformativeText(
            "Không tìm thấy FFmpeg trong PATH hệ thống.\n\n"
            "Tính năng ghép nối các câu audio và điều chỉnh tốc độ sẽ không hoạt động. "
            "Vui lòng cài đặt FFmpeg và thêm nó vào PATH."
        )
        msg_box.setWindowTitle("Lỗi Dependency")
        msg_box.exec_()
        return False
    return True

if __name__ == '__main__':
    app = QApplication(sys.argv)

    # Chỉ chạy ứng dụng nếu các kiểm tra ban đầu thành công
    if initial_checks():
        main_window = ChatterboxGUI()
        main_window.show()
        sys.exit(app.exec_())