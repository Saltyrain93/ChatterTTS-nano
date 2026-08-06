import os
from PyQt5.QtCore import QUrl, QObject, pyqtSignal
from PyQt5.QtWidgets import QMessageBox

try:
    from PyQt5.QtMultimedia import QMediaPlayer, QMediaContent
    MULTIMEDIA_AVAILABLE = True
except ImportError:
    MULTIMEDIA_AVAILABLE = False
    # Tạo các lớp giả để code không bị lỗi khi import
    class QMediaPlayer:
        PlayingState = 1
        StoppedState = 0
        def __init__(self, parent=None): pass
        def state(self): return self.StoppedState
        def stop(self): pass
        def setMedia(self, content): pass
        def play(self): pass
    class QMediaContent:
        def __init__(self, url=None): pass

class AudioPlayer(QObject):
    """Lớp quản lý việc phát audio, giúp code trong GUI chính gọn gàng hơn."""
    state_changed = pyqtSignal(int)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._player = QMediaPlayer()
        self._player.stateChanged.connect(self.state_changed.emit)

    def play_file(self, file_path, use_cache_buster=False):
        """Phát một file audio từ đường dẫn."""
        self.stop()
        if os.path.exists(file_path):
            url = QUrl.fromLocalFile(file_path)
            # Thêm 'cache buster' để đảm bảo file được đọc lại từ đĩa,
            # hữu ích khi nghe thử file có tên không đổi
            if use_cache_buster:
                import time
                url.setQuery(f"cachebuster={int(time.time() * 1000)}")

            self._player.setMedia(QMediaContent(url))
            self._player.play()
        else:
            QMessageBox.warning(None, "Lỗi", f"File không tồn tại: {file_path}")

    def stop(self):
        """Dừng phát audio."""
        if self._player.state() == QMediaPlayer.PlayingState:
            self._player.stop()
    
    def get_state(self):
        """Lấy trạng thái hiện tại của trình phát."""
        return self._player.state()