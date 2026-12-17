"""Audio loading, feature extraction, a small mel CNN and plain-English rationale for NightShift audio."""
from __future__ import annotations

import io
import math
import wave
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch.nn as nn
from scipy.fft import dct
from scipy.ndimage import zoom
from scipy.signal import resample_poly, stft

SR = 22050
DURATION = 5.0
N_SAMPLES = int(SR * DURATION)
N_MELS = 64
MAX_FRAMES = 128
N_MFCC = 20

HALLWAY_THREATS = ("footsteps", "door_wood_knock", "door_wood_creaks", "glass_breaking", "laughing")
OFFICE_NOISES = ("breathing", "coughing", "sneezing", "keyboard_typing", "mouse_click")
AMBIENT_SAFE = ("rain", "wind", "clock_tick", "water_drops", "crickets", "crackling_fire",
                "washing_machine", "vacuum_cleaner", "thunderstorm", "sea_waves")
SELECTED_CATEGORIES = sorted(HALLWAY_THREATS + OFFICE_NOISES + AMBIENT_SAFE)
GROUPS = ["ambient_safe", "hallway_threat", "office_noise"]
GROUP_TO_IDX = {g: i for i, g in enumerate(GROUPS)}
CATEGORY_TO_GROUP = {
    **{c: "hallway_threat" for c in HALLWAY_THREATS},
    **{c: "office_noise" for c in OFFICE_NOISES},
    **{c: "ambient_safe" for c in AMBIENT_SAFE},
}

_SPECTRAL = ["centroid", "bandwidth", "rolloff", "zcr", "rms", "flatness"]
TABULAR_FEATURES = (
    [f"mfcc_{i}_mean" for i in range(N_MFCC)]
    + [f"mfcc_{i}_std" for i in range(N_MFCC)]
    + [f"dmfcc_{i}_mean" for i in range(N_MFCC)]
    + [f"dmfcc_{i}_std" for i in range(N_MFCC)]
    + [f"{n}_{s}" for n in _SPECTRAL for s in ("mean", "std")]
)


def signal_rms(y: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(y, dtype=np.float64)))) if y.size else 0.0


def _read_wave_stdlib(src) -> tuple[np.ndarray, int]:
    fh = io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else str(src)
    with wave.open(fh, "rb") as w:
        n_ch, width, rate, frames = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(frames)
    if width == 1:
        y = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        y = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif width == 4:
        y = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported sample width: {width}")
    if n_ch > 1:
        y = y[: (len(y) // n_ch) * n_ch].reshape(-1, n_ch)
    return y, rate


def load_audio(source, sr: int = SR, duration: float = DURATION, normalize: bool = True) -> tuple[np.ndarray, float]:
    """Load a WAV (path or bytes), mono, resample, fix length. Returns (signal, raw_rms before normalization)."""
    try:
        import soundfile as sf
        if isinstance(source, (bytes, bytearray)):
            y, orig_sr = sf.read(io.BytesIO(bytes(source)), dtype="float32")
        else:
            y, orig_sr = sf.read(str(source), dtype="float32")
    except Exception:
        y, orig_sr = _read_wave_stdlib(source if isinstance(source, (bytes, bytearray)) else Path(source))
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if orig_sr != sr and y.size:
        g = math.gcd(int(sr), int(orig_sr))
        y = resample_poly(y, int(sr) // g, int(orig_sr) // g).astype(np.float32)
    raw_rms = signal_rms(y)
    target = int(sr * duration)
    if y.size < target:
        y = np.pad(y, (0, target - y.size))
    elif y.size > target:
        start = (y.size - target) // 2
        y = y[start:start + target]
    if normalize:
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        if peak > 1e-4:
            y = y / peak
    return y.astype(np.float32), raw_rms


def _finite(x: float) -> float:
    x = float(x)
    return x if np.isfinite(x) else 0.0


@lru_cache(maxsize=8)
def _mel_filterbank(sr: int, n_fft: int, n_mels: int) -> np.ndarray:
    fmax = sr / 2.0
    m_min, m_max = 0.0, 2595.0 * np.log10(1.0 + fmax / 700.0)
    m_pts = np.linspace(m_min, m_max, n_mels + 2)
    hz_pts = 700.0 * (10.0 ** (m_pts / 2595.0) - 1.0)
    freqs = np.linspace(0.0, fmax, n_fft // 2 + 1)
    fb = np.zeros((n_mels, freqs.size), dtype=np.float32)
    for i in range(n_mels):
        lo, mid, hi = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
        up = (freqs - lo) / max(mid - lo, 1e-9)
        dn = (hi - freqs) / max(hi - mid, 1e-9)
        tri = np.maximum(0.0, np.minimum(up, dn))
        fb[i] = tri * (2.0 / max(hi - lo, 1e-9))
    return fb


def _stft_mag(y: np.ndarray, sr: int = SR, n_fft: int = 1024, hop: int = 512) -> tuple[np.ndarray, np.ndarray]:
    freqs, _, Z = stft(y, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop, nfft=n_fft, boundary="zeros")
    return freqs.astype(np.float32), np.abs(Z).astype(np.float32)


def _log_mel_frames(y: np.ndarray, sr: int = SR, n_mels: int = N_MELS, n_fft: int = 1024, hop: int = 512) -> np.ndarray:
    _, mag = _stft_mag(y, sr=sr, n_fft=n_fft, hop=hop)
    S = _mel_filterbank(sr, n_fft, n_mels) @ (mag * mag)
    ref = max(float(S.max()), 1e-10)
    S_db = 10.0 * np.log10(np.maximum(S, 1e-10) / ref)
    return np.maximum(S_db, -80.0).astype(np.float32)


def _delta(M: np.ndarray, half: int = 2) -> np.ndarray:
    if M.shape[1] < 2:
        return np.zeros_like(M)
    pad = np.pad(M, ((0, 0), (half, half)), mode="edge")
    num = sum(n * (pad[:, half + n: half + n + M.shape[1]] - pad[:, half - n: half - n + M.shape[1]]) for n in range(1, half + 1))
    denom = 2.0 * sum(n * n for n in range(1, half + 1))
    return (num / denom).astype(np.float32)


def extract_tabular_features(y: np.ndarray, sr: int = SR) -> dict[str, float]:
    y = np.nan_to_num(np.asarray(y, dtype=np.float32))
    n_fft, hop = 1024, 512
    freqs, mag = _stft_mag(y, sr=sr, n_fft=n_fft, hop=hop)
    power = mag * mag
    S_db = _log_mel_frames(y, sr=sr, n_mels=N_MELS, n_fft=n_fft, hop=hop)
    mfcc = dct(S_db, type=2, axis=0, norm="ortho")[:N_MFCC]
    dmfcc = _delta(mfcc, half=2)
    feat: dict[str, float] = {}
    for i in range(N_MFCC):
        feat[f"mfcc_{i}_mean"] = _finite(mfcc[i].mean())
        feat[f"mfcc_{i}_std"] = _finite(mfcc[i].std())
        feat[f"dmfcc_{i}_mean"] = _finite(dmfcc[i].mean())
        feat[f"dmfcc_{i}_std"] = _finite(dmfcc[i].std())
    mag_sum = np.maximum(mag.sum(axis=0), 1e-10)
    centroid = (freqs[:, None] * mag).sum(axis=0) / mag_sum
    bandwidth = np.sqrt(np.maximum(((freqs[:, None] - centroid[None, :]) ** 2 * mag).sum(axis=0) / mag_sum, 0.0))
    cum = np.cumsum(power, axis=0)
    thresh = 0.85 * np.maximum(cum[-1], 1e-10)
    rolloff = freqs[np.argmax(cum >= thresh[None, :], axis=0)]
    p_safe = np.maximum(power, 1e-10)
    flatness = np.exp(np.mean(np.log(p_safe), axis=0)) / np.mean(p_safe, axis=0)
    padded = np.pad(y, (n_fft // 2, n_fft // 2))
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop]
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    zcr = np.mean(np.abs(np.diff(np.signbit(frames), axis=1)), axis=1)
    series = {"centroid": centroid, "bandwidth": bandwidth, "rolloff": rolloff, "zcr": zcr, "rms": rms, "flatness": flatness}
    for name in _SPECTRAL:
        feat[f"{name}_mean"] = _finite(series[name].mean())
        feat[f"{name}_std"] = _finite(series[name].std())
    return {k: feat[k] for k in TABULAR_FEATURES}


def extract_log_mel(y: np.ndarray, sr: int = SR, n_mels: int = N_MELS, max_frames: int = MAX_FRAMES) -> np.ndarray:
    y = np.nan_to_num(np.asarray(y, dtype=np.float32))
    S_db = _log_mel_frames(y, sr=sr, n_mels=n_mels)
    out = zoom(S_db, (1.0, max_frames / S_db.shape[1]), order=1)
    if out.shape[1] > max_frames:
        out = out[:, :max_frames]
    elif out.shape[1] < max_frames:
        out = np.pad(out, ((0, 0), (0, max_frames - out.shape[1])), mode="edge")
    out = np.nan_to_num(out)
    std = float(out.std())
    if std < 1e-6:
        return np.zeros((1, n_mels, max_frames), dtype=np.float32)
    return ((out - out.mean()) / (std + 1e-6)).astype(np.float32)[None, :, :]


def mel_preview_uint8(mel: np.ndarray, out_h: int = 32, out_w: int = 48) -> list[list[int]]:
    m = np.nan_to_num(np.asarray(mel, dtype=np.float32))
    if m.ndim == 3:
        m = m[0]
    m = zoom(m, (out_h / m.shape[0], out_w / m.shape[1]), order=1)
    m = m[:out_h, :out_w]
    if m.shape != (out_h, out_w):
        m = np.pad(m, ((0, out_h - m.shape[0]), (0, out_w - m.shape[1])), mode="edge")
    lo, hi = float(m.min()), float(m.max())
    if hi - lo < 1e-9:
        return np.zeros((out_h, out_w), dtype=np.uint8).tolist()
    return np.round((m - lo) / (hi - lo) * 255.0).astype(np.uint8).tolist()


class SmallMelCNN(nn.Module):
    def __init__(self, n_classes: int = 3, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(64, n_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


_CUES = {
    "rms_std": ("Sharp transient bursts (RMS variability {z})", "Steady, even loudness (RMS variability {z})"),
    "zcr_mean": ("High zero-crossing rate ({z}) typical of impact or speech", "Low zero-crossing rate ({z}) typical of hum or rumble"),
    "centroid_mean": ("Bright, high-pitched spectrum (centroid {z})", "Dark, low-pitched spectrum (centroid {z})"),
    "flatness_mean": ("Noise-like, flat spectrum (flatness {z})", "Tonal, structured spectrum (flatness {z})"),
    "bandwidth_mean": ("Wide frequency spread (bandwidth {z})", "Narrow frequency spread (bandwidth {z})"),
    "rolloff_mean": ("Energy reaches high frequencies (rolloff {z})", "Energy stays in low frequencies (rolloff {z})"),
}


def audio_reasons(feat: dict[str, float], stats: dict[str, dict], predicted_group: str, top_cue: str, top: int = 3) -> list[str]:
    scored = []
    for key in _CUES:
        st = stats.get(key) or {}
        sd = float(st.get("std", 0.0) or 0.0)
        if key not in feat or sd <= 1e-9:
            continue
        z = (float(feat[key]) - float(st.get("mean", 0.0))) / sd
        if np.isfinite(z) and abs(z) >= 0.6:
            scored.append((abs(z), z, key))
    scored.sort(reverse=True)
    lines = [_CUES[k][0 if z > 0 else 1].format(z=f"{z:+.1f}s") for _, z, k in scored[:top]]
    if not lines:
        lines.append(f"No extreme acoustic cue; strongest signal was {str(top_cue).replace('_', ' ')} "
                     f"({str(predicted_group).replace('_', ' ')}).")
    return lines
