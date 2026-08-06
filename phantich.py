import tkinter as tk
from tkinter import filedialog, ttk
import numpy as np
from scipy.io import wavfile
from scipy.signal import medfilt, find_peaks
from scipy.fft import rfft
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import pandas as pd
import os

# Placeholder functions (replace with actual implementations if available)
def estimate_pitch(frame, sr):
    return 0.0  # Placeholder: returns pitch in Hz

def score_speed(wpm):
    return 5.0  # Placeholder: returns score 0-10

def score_volume(dbfs, clipping, voiced_ratio):
    return 5.0  # Placeholder: returns score 0-10

def score_pronunciation(snr, flatness):
    return 5.0  # Placeholder: returns score 0-10

def score_intonation(pitch_std):
    return 5.0  # Placeholder: returns score 0-10

def score_expression(pitch_std, energy_var):
    return 5.0  # Placeholder: returns score 0-10

# Weights for overall score
weights = {
    "pron": 0.3,
    "intonation": 0.2,
    "speed": 0.2,
    "volume": 0.2,
    "expression": 0.1
}

# Constants
eps = 1e-10
frame_len = 2048
hop_len = 512

class AudioAnalyzerGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("WAV File Audio Analyzer")
        self.root.geometry("1000x700")

        # Create main frame
        self.main_frame = ttk.Frame(self.root, padding="10")
        self.main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # File selection
        self.file_label = ttk.Label(self.main_frame, text="No file selected")
        self.file_label.grid(row=0, column=0, columnspan=2, sticky=tk.W)
        ttk.Button(self.main_frame, text="Load WAV File", command=self.load_file).grid(row=0, column=2, sticky=tk.E)

        # Text area for analysis summary
        self.summary_text = tk.Text(self.main_frame, height=20, width=50)
        self.summary_text.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S))
        self.summary_text.config(state='disabled')

        # Metrics table
        self.tree = ttk.Treeview(self.main_frame, columns=("Metric", "Value"), show="headings")
        self.tree.heading("Metric", text="Metric")
        self.tree.heading("Value", text="Value")
        self.tree.grid(row=1, column=2, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Waveform plot
        self.fig, self.ax = plt.subplots(figsize=(6, 2))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.main_frame)
        self.canvas.get_tk_widget().grid(row=2, column=0, columnspan=3, sticky=(tk.W, tk.E))

        # Configure grid weights
        self.main_frame.columnconfigure(0, weight=1)
        self.main_frame.columnconfigure(1, weight=1)
        self.main_frame.columnconfigure(2, weight=1)
        self.main_frame.rowconfigure(1, weight=1)

    def load_file(self):
        file_path = filedialog.askopenfilename(filetypes=[("WAV files", "*.wav")])
        if file_path:
            self.file_label.config(text=os.path.basename(file_path))
            self.analyze_audio(file_path)

    def analyze_audio(self, file_path):
        # Read WAV file
        sr, data = wavfile.read(file_path)

        # Convert to mono if stereo
        if data.ndim > 1:
            data = data.mean(axis=1)

        # Normalize to float in [-1,1]
        if data.dtype == np.int16:
            data = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            data = data.astype(np.float32) / 2147483648.0
        elif data.dtype == np.uint8:
            data = (data.astype(np.float32) - 128) / 128.0
        else:
            data = data.astype(np.float32)

        duration = len(data) / sr

        # RMS and dBFS
        rms = np.sqrt(np.mean(data**2) + eps)
        dbfs = 20 * np.log10(rms + eps)

        # Peak and clipping
        peak = np.max(np.abs(data))
        clipping = float(np.sum(np.abs(data) >= 0.9999)) / len(data)

        # Frame-based analysis
        frames = []
        for start in range(0, len(data) - frame_len, hop_len):
            frame = data[start:start + frame_len]
            frames.append(frame)
        frames = np.array(frames)
        frame_rms = np.sqrt(np.mean(frames**2, axis=1) + eps)
        frame_db = 20 * np.log10(frame_rms + eps)
        sorted_db = np.sort(frame_db)
        noise_floor_db = np.mean(sorted_db[:max(1, int(0.1 * len(sorted_db)))])
        voiced_mask = frame_db > (noise_floor_db + 6.0)
        voiced_ratio = voiced_mask.mean()

        # Envelope peak detection
        envelope = np.abs(data)
        env_smooth = medfilt(envelope, kernel_size=201)
        window = np.ones(int(0.05 * sr)) / float(int(0.05 * sr))
        env_smooth = np.convolve(env_smooth, window, mode='same')
        peaks, _ = find_peaks(env_smooth, height=np.max(env_smooth) * 0.2, distance=int(0.06 * sr))
        peaks_per_sec = len(peaks) / duration if duration > 0 else 0
        wpm_est = (peaks_per_sec / 1.6) * 60.0

        # Pitch estimation
        pitches = []
        for i, frame in enumerate(frames):
            if voiced_mask[i]:
                p = estimate_pitch(frame * np.hamming(len(frame)), sr)
                if 50 < p < 1000:
                    pitches.append(p)
        pitches = np.array(pitches) if len(pitches) > 0 else np.array([0.0])
        median_pitch = float(np.median(pitches)) if len(pitches) > 0 else 0.0
        mean_pitch = float(np.mean(pitches)) if len(pitches) > 0 else 0.0
        pitch_std = float(np.std(pitches)) if len(pitches) > 0 else 0.0

        # Spectral flatness
        spec = np.abs(rfft(data * np.hamming(len(data))))
        geom_mean = np.exp(np.mean(np.log(spec + eps)))
        arith_mean = np.mean(spec + eps)
        spec_flatness = float(geom_mean / arith_mean)

        # Metrics
        median_voiced_db = np.median(frame_db[voiced_mask]) if voiced_ratio > 0 else noise_floor_db
        snr_db = median_voiced_db - noise_floor_db
        energy_var = float(np.std(frame_db))

        # Scores
        speed_score = score_speed(wpm_est)
        volume_score = score_volume(dbfs, clipping, voiced_ratio)
        pron_score = score_pronunciation(snr_db, spec_flatness)
        intonation_score = score_intonation(pitch_std)
        expression_score = score_expression(pitch_std, energy_var)

        overall = (pron_score * weights["pron"] +
                   intonation_score * weights["intonation"] +
                   speed_score * weights["speed"] +
                   volume_score * weights["volume"] +
                   expression_score * weights["expression"])
        overall = round(overall, 1)

        # Update summary text
        summary = f"""
Analysis results for: {os.path.basename(file_path)}

Duration: {duration:.2f} s
Sample rate: {sr} Hz
RMS (dBFS): {dbfs:.1f} dBFS
Peak level: {peak:.3f}
Clipping fraction: {clipping*100:.3f}%
Voiced frames ratio: {voiced_ratio*100:.1f}%
Estimated speaking rate (WPM, heuristic): {wpm_est:.0f} wpm
Peaks-per-sec (syllable-like): {peaks_per_sec:.2f} peaks/s
Median pitch (Hz): {median_pitch:.1f} Hz
Pitch mean (Hz): {mean_pitch:.1f} Hz
Pitch std (Hz): {pitch_std:.1f} Hz
Estimated SNR (voiced median dB - noise floor dB): {snr_db:.1f} dB
Spectral flatness (0-1): {spec_flatness:.3f}
Short-term energy std (dB): {energy_var:.2f} dB

Scores (0-10 scale):
- Pronunciation / Clarity: {pron_score}
- Intonation / Melody: {intonation_score}
- Speed / Pacing: {speed_score}
- Volume & Stability: {volume_score}
- Expression / Emotion: {expression_score}

Overall score (weighted average): {overall} / 10.0
"""
        self.summary_text.config(state='normal')
        self.summary_text.delete(1.0, tk.END)
        self.summary_text.insert(tk.END, summary)
        self.summary_text.config(state='disabled')

        # Update metrics table
        for item in self.tree.get_children():
            self.tree.delete(item)
        metrics = [
            ("Duration (s)", f"{duration:.2f}"),
            ("Sample rate (Hz)", f"{sr}"),
            ("RMS (dBFS)", f"{dbfs:.1f}"),
            ("Peak level", f"{peak:.3f}"),
            ("Clipping %", f"{clipping*100:.3f}%"),
            ("Voiced ratio %", f"{voiced_ratio*100:.1f}%"),
            ("Estimated WPM", f"{wpm_est:.0f}"),
            ("Median pitch (Hz)", f"{median_pitch:.1f}"),
            ("Pitch std (Hz)", f"{pitch_std:.1f}"),
            ("SNR (dB)", f"{snr_db:.1f}"),
            ("Spectral flatness", f"{spec_flatness:.3f}"),
            ("Overall score (0-10)", f"{overall}")
        ]
        for metric, value in metrics:
            self.tree.insert("", tk.END, values=(metric, value))

        # Update waveform plot
        self.ax.clear()
        t = np.linspace(0, duration, num=len(data))
        self.ax.plot(t, data)
        self.ax.set_title("Waveform")
        self.ax.set_xlabel("Time (s)")
        self.ax.set_ylabel("Amplitude")
        self.canvas.draw()

if __name__ == "__main__":
    root = tk.Tk()
    app = AudioAnalyzerGUI(root)
    root.mainloop()