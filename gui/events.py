from PyQt5.QtCore import QEvent

# --- CÁC LỚP SỰ KIỆN TÙY CHỈNH ĐỂ GIAO TIẾP GIỮA CÁC LUỒNG ---

class QTestFinishedEvent(QEvent):
    """Sự kiện được gửi khi tác vụ nghe thử hoàn tất (thành công hoặc thất bại)."""
    EVENT_TYPE = QEvent.Type(QEvent.User + 1)
    def __init__(self):
        super().__init__(self.EVENT_TYPE)

class QErrorMessageEvent(QEvent):
    """Sự kiện mang thông báo lỗi để hiển thị trên GUI."""
    EVENT_TYPE = QEvent.Type(QEvent.User + 2)
    def __init__(self, message, title="Lỗi"):
        super().__init__(self.EVENT_TYPE)
        self.message = message
        self.title = title

class QPlayRequestEvent(QEvent):
    """Sự kiện yêu cầu luồng GUI chính phát một file audio."""
    EVENT_TYPE = QEvent.Type(QEvent.User + 3)
    def __init__(self, file_path):
        super().__init__(self.EVENT_TYPE)
        self.file_path = file_path