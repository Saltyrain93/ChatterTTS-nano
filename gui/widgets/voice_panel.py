import os
from PyQt5.QtWidgets import (QGroupBox, QVBoxLayout, QHBoxLayout, QRadioButton, 
                             QListWidget, QListWidgetItem, QWidget, QLabel, QPushButton)
from PyQt5.QtGui import QIcon
from PyQt5.QtMultimedia import QMediaPlayer

import engine
from config import get_predefined_voices_path, get_reference_audio_path
from ..player import MULTIMEDIA_AVAILABLE

class VoicePanel(QGroupBox):
    def __init__(self, audio_player, parent=None):
        super().__init__("Chọn Giọng", parent)
        self.audio_player = audio_player
        self.currently_playing_button = None
        self.currently_playing_file = None
        
        self.play_icon = self.style().standardIcon(self.style().SP_MediaPlay)
        self.stop_icon = self.style().standardIcon(self.style().SP_MediaStop)
        
        self._create_widgets()
        self._connect_signals()
        
        self.populate_predefined_voices()
        self.populate_clone_voices()
        self.update_voice_mode_ui()

    def _create_widgets(self):
        layout = QVBoxLayout(self)
        
        mode_layout = QHBoxLayout()
        self.predefined_radio = QRadioButton("Giọng có sẵn")
        self.clone_radio = QRadioButton("Clone Giọng")
        self.predefined_radio.setChecked(True)
        mode_layout.addWidget(self.predefined_radio)
        mode_layout.addWidget(self.clone_radio)
        layout.addLayout(mode_layout)

        self.predefined_list = QListWidget()
        self.clone_list = QListWidget()
        layout.addWidget(self.predefined_list)
        layout.addWidget(self.clone_list)

    def _connect_signals(self):
        self.predefined_radio.toggled.connect(self.update_voice_mode_ui)
        if self.audio_player:
            self.audio_player.state_changed.connect(self.on_player_state_changed)

    def populate_predefined_voices(self):
        self.predefined_list.clear()
        voices = engine.get_predefined_voices()
        path = get_predefined_voices_path(ensure_absolute=True)
        for v in voices:
            self._create_voice_list_item(v["display_name"], str(path / v["filename"]), self.predefined_list)
        if voices:
            self.predefined_list.setCurrentRow(0)
            
    def populate_clone_voices(self):
        self.clone_list.clear()
        files = engine.get_valid_reference_files()
        path = get_reference_audio_path(ensure_absolute=True)
        if not files:
            item = QListWidgetItem("Không có file tham khảo (đặt file .wav, .mp3 vào 'reference_audios')")
            item.setFlags(item.flags() & ~item.flags()) # Vô hiệu hóa item
            self.clone_list.addItem(item)
        else:
            for f in files:
                self._create_voice_list_item(f, str(path / f), self.clone_list)
            if files:
                self.clone_list.setCurrentRow(0)
                
    def _create_voice_list_item(self, display_text, file_path, list_widget):
        item_widget = QWidget()
        item_layout = QHBoxLayout(item_widget)
        item_layout.setContentsMargins(5, 2, 5, 2)
        
        label = QLabel(display_text)
        label.setWordWrap(True)
        
        play_button = QPushButton()
        play_button.setIcon(self.play_icon)
        play_button.setFixedSize(28, 28)
        play_button.setToolTip("Nghe thử giọng mẫu (nhấn lại để dừng)")
        
        if not MULTIMEDIA_AVAILABLE:
            play_button.setEnabled(False)
            play_button.setToolTip("Cần QtMultimedia để nghe thử")
        else:
            play_button.clicked.connect(lambda _, fp=file_path, btn=play_button: self.play_sample(fp, btn))
            
        item_layout.addWidget(label)
        item_layout.addStretch()
        item_layout.addWidget(play_button)
        
        list_item = QListWidgetItem(list_widget)
        list_item.setSizeHint(item_widget.sizeHint())
        list_widget.addItem(list_item)
        list_widget.setItemWidget(list_item, item_widget)
        list_item.setData(1, file_path) # Lưu đường dẫn file vào item
        
    def play_sample(self, file_path, button):
        if not self.audio_player: return
        
        # Nếu đang phát đúng file này thì dừng lại
        if self.audio_player.get_state() == QMediaPlayer.PlayingState and self.currently_playing_file == file_path:
            self.audio_player.stop()
            return

        # Dừng bất cứ file nào đang phát
        self.audio_player.stop()

        # Phát file mới
        self.currently_playing_button = button
        self.currently_playing_file = file_path
        self.audio_player.play_file(file_path)
        button.setIcon(self.stop_icon)
        
    def on_player_state_changed(self, state):
        if state == QMediaPlayer.StoppedState:
            if self.currently_playing_button:
                self.currently_playing_button.setIcon(self.play_icon)
            self.currently_playing_button = None
            self.currently_playing_file = None
            
    def update_voice_mode_ui(self):
        is_predefined = self.predefined_radio.isChecked()
        self.predefined_list.setVisible(is_predefined)
        self.clone_list.setVisible(not is_predefined)

    def get_current_voice_path(self):
        if self.predefined_radio.isChecked():
            item = self.predefined_list.currentItem()
        else:
            item = self.clone_list.currentItem()
        return item.data(1) if item and item.data(1) else None

    def get_clone_voice_list(self):
        """Trả về danh sách các giọng clone dưới dạng (display_name, file_path)."""
        voice_list = []
        for i in range(self.clone_list.count()):
            item = self.clone_list.item(i)
            file_path = item.data(1)
            if file_path:
                # Lấy display name từ label của widget
                widget = self.clone_list.itemWidget(item)
                label = widget.findChild(QLabel)
                if label:
                    display_name = label.text()
                    voice_list.append((display_name, file_path))
        return voice_list
    