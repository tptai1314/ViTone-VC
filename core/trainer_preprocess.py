"""Training Step 1 & 2: Audio Loading, Silero VAD Slicing, and Feature Extraction (ContentVec + RMVPE + Spec).

Supports any audio format (.wav, .mp3, .flac, .ogg, .m4a), slices clean speech
segments (2.0-5.5 s) using Silero VAD, optionally denoises with RNNoise, and
extracts exact RVC v2 training features (`phone`, `pitch`, `pitchf`, `spec`).
"""

from __future__ import annotations

import gc
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import av
import numpy as np
import soundfile as sf
import soxr
import torch
from scipy.signal import butter, filtfilt
from silero_vad import get_speech_timestamps, load_silero_vad

from core.content_encoder import ContentVecEncoder
from core.pitch import RMVPEExtractor, quantize_f0_rvc
from core.preprocess import RNNoiseDenoiser

ProgressCallback = Callable[[str, float, str], None]


@dataclass
class PreparedDataset:
    work_dir: Path
    sample_rate: int
    hop_size: int
    clip_files: list[Path]
    total_speech_sec: float
    total_frames: int


def load_audio_mono(path: str | Path, target_sr: int) -> np.ndarray:
    """Decode any audio file (.wav/.mp3/.flac/.m4a/.ogg) to mono float32 at `target_sr`."""
    p = Path(path)
    try:
        data, sr = sf.read(str(p), dtype="float32", always_2d=True)
        mono = data.mean(axis=1).astype(np.float32, copy=False)
    except Exception:
        # Fallback to PyAV for .mp3 / .m4a / .aac / video containers
        chunks: list[np.ndarray] = []
        sr = target_sr
        with av.open(str(p)) as container:
            stream = next((s for s in container.streams if s.type == "audio"), None)
            if stream is None:
                raise ValueError(f"Khong tim thay kenh am thanh trong file: {p.name}")
            sr = int(stream.rate or target_sr)
            resampler = av.audio.resampler.AudioResampler(format="fltp", layout="mono", rate=sr)
            for frame in container.decode(stream):
                for out_frame in resampler.resample(frame):
                    arr = out_frame.to_ndarray()
                    chunks.append(arr.reshape(-1).astype(np.float32, copy=False))
        if not chunks:
            raise ValueError(f"File am thanh rong: {p.name}")
        mono = np.concatenate(chunks)

    if sr != target_sr:
        mono = soxr.resample(mono, sr, target_sr, quality="HQ").astype(np.float32, copy=False)
    return np.ascontiguousarray(mono, dtype=np.float32)


def _highpass_and_normalize(audio: np.ndarray, sr: int) -> np.ndarray:
    """Official RVC 48 Hz high-pass filter + peak normalization (-1 dBFS)."""
    if audio.size < 64:
        return audio
    b, a = butter(N=5, Wn=48.0 / (sr * 0.5), btype="high")
    filtered = filtfilt(b, a, audio).astype(np.float32)
    peak = float(np.max(np.abs(filtered)))
    if peak > 1e-5:
        filtered = filtered * (0.90 / max(peak, 0.90))
    return np.ascontiguousarray(filtered, dtype=np.float32)


def slice_speech_clips(
    audio: np.ndarray,
    sr: int,
    min_sec: float = 1.5,
    max_sec: float = 5.0,
) -> list[np.ndarray]:
    """Use Silero VAD (ONNX CPU) to extract clean speech segments between `min_sec` and `max_sec`."""
    vad_model = load_silero_vad(onnx=True)
    wav_16k = soxr.resample(audio, sr, 16000, quality="LQ").astype(np.float32, copy=False)
    timestamps = get_speech_timestamps(
        torch.from_numpy(wav_16k),
        vad_model,
        sampling_rate=16000,
        threshold=0.45,
        min_speech_duration_ms=500,
        min_silence_duration_ms=250,
        speech_pad_ms=120,
    )

    min_len = int(min_sec * sr)
    max_len = int(max_sec * sr)
    clips: list[np.ndarray] = []

    if not timestamps:
        # Fallback: fixed sliding window if audio is synthetic or continuous without pauses
        step = int(max_len * 0.85)
        for start in range(0, max(1, audio.size - min_len + 1), step):
            seg = audio[start : start + max_len]
            if seg.size >= min_len:
                clips.append(seg)
        if not clips and audio.size >= int(0.8 * sr):
            clips.append(audio[:max_len])
        return clips

    # Merge adjacent short VAD segments up to `max_len`, split overly long ones cleanly
    buf: list[np.ndarray] = []
    buf_len = 0
    for ts in timestamps:
        s = int(round(ts["start"] * sr / 16000.0))
        e = min(audio.size, int(round(ts["end"] * sr / 16000.0)))
        seg = audio[s:e]
        if seg.size == 0:
            continue

        if seg.size > max_len:
            if buf_len >= min_len:
                clips.append(np.concatenate(buf))
            buf, buf_len = [], 0
            step = int(max_len * 0.9)
            for pos in range(0, seg.size, step):
                sub = seg[pos : pos + max_len]
                if sub.size >= min_len:
                    clips.append(sub)
            continue

        if buf_len + seg.size > max_len and buf_len >= min_len:
            clips.append(np.concatenate(buf))
            buf, buf_len = [], 0

        buf.append(seg)
        buf_len += seg.size

    if buf_len >= min_len:
        clips.append(np.concatenate(buf))
    elif buf_len > 0 and not clips:
        clips.append(np.concatenate(buf))

    return clips


def compute_linear_spec(wav: torch.Tensor, n_fft: int = 2048, hop_size: int = 400, win_size: int = 2048) -> torch.Tensor:
    """Compute official RVC v2 linear magnitude spectrogram [1025, T_frames]."""
    pad = (n_fft - hop_size) // 2
    y = torch.nn.functional.pad(wav.unsqueeze(0).unsqueeze(0), (pad, pad), mode="reflect").squeeze(0)
    window = torch.hann_window(win_size, device=wav.device, dtype=torch.float32)
    spec = torch.stft(
        y,
        n_fft=n_fft,
        hop_length=hop_size,
        win_length=win_size,
        window=window,
        center=False,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    mag = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-6)
    return mag.squeeze(0)  # [1025, T_frames]


def prepare_training_dataset(
    audio_paths: list[str | Path],
    voice_name: str,
    sample_rate: int = 40000,
    use_denoise: bool = True,
    device: str = "cuda",
    cache_root: str | Path = "assets/train_cache",
    on_progress: ProgressCallback | None = None,
    stop_event: threading.Event | None = None,
) -> PreparedDataset:
    """Run Steps 1 & 2: load, optionally denoise, VAD-slice, and extract RVC v2 features."""
    hop_size = 480 if sample_rate == 48000 else 400
    work_dir = Path(cache_root) / voice_name
    work_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale clip files from any earlier run with same name
    for old in work_dir.glob("clip_*.pt"):
        old.unlink()

    def _emit(stage: str, pct: float, msg: str) -> None:
        if on_progress is not None:
            on_progress(stage, pct, msg)

    def _check_stop() -> None:
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError("Nguoi dung da dung qua trinh hoc giong.")

    # --- Step 1: Load, Denoise, Highpass, VAD Slice ---
    _emit("preprocess", 0.02, f"Dang doc {len(audio_paths)} file am thanh...")
    all_clips: list[np.ndarray] = []
    denoiser = RNNoiseDenoiser(sample_rate=sample_rate) if use_denoise else None

    try:
        for idx, ap in enumerate(audio_paths):
            _check_stop()
            raw = load_audio_mono(ap, target_sr=sample_rate)
            if denoiser is not None:
                denoiser.reset()
                # Process in 0.5 s chunks to keep peak RAM tiny
                step = sample_rate // 2
                cleaned = [denoiser.process(raw[i : i + step])[0] for i in range(0, raw.size, step)]
                raw = np.concatenate(cleaned)
            raw = _highpass_and_normalize(raw, sample_rate)
            clips = slice_speech_clips(raw, sample_rate)
            all_clips.extend(clips)
            _emit(
                "preprocess",
                0.02 + 0.13 * ((idx + 1) / max(1, len(audio_paths))),
                f"Da cat {len(all_clips)} doan giong sach tu {Path(ap).name}",
            )
    finally:
        if denoiser is not None:
            denoiser.close()

    if not all_clips:
        raise ValueError("Khong tim thay doan giong noi nao du dai (>= 1.5 giay) trong file dau vao.")

    total_speech_sec = sum(c.size for c in all_clips) / sample_rate
    _emit("features", 0.16, f"Tong thoi luong giong sach: {total_speech_sec:.1f}s ({len(all_clips)} doan). Dang nap ContentVec & RMVPE...")

    # --- Step 2: Feature Extraction (ContentVec 768-dim + RMVPE F0 + Linear Spec) ---
    content_enc = ContentVecEncoder(model_dir="assets/weights/contentvec-best", device=device, use_fp16=True)
    rmvpe = RMVPEExtractor(model_path="assets/weights/rmvpe.pt", device=device, use_fp16=True)

    clip_files: list[Path] = []
    total_frames = 0

    try:
        for i, clip in enumerate(all_clips):
            _check_stop()
            # Trim clip to exact multiple of hop_size so wav, spec, phone, and f0 align 1:1
            n_frames = clip.size // hop_size
            if n_frames < 40:  # Need >= 40 frames (0.4s) for segment_size=32
                continue
            wav_aligned = clip[: n_frames * hop_size]
            wav_16k = soxr.resample(wav_aligned, sample_rate, 16000, quality="HQ").astype(np.float32, copy=False)

            wav_16k_t = torch.from_numpy(wav_16k)
            feats = content_enc.extract(wav_16k_t, target_frames=n_frames)[0].float().cpu()  # [T, 768]
            f0 = rmvpe.infer(wav_16k_t, target_frames=n_frames)
            pitch, pitchf = quantize_f0_rvc(f0)
            pitch = pitch[0].cpu()    # [T] int64
            pitchf = pitchf[0].cpu()  # [T] float32

            wav_t = torch.from_numpy(wav_aligned)
            spec = compute_linear_spec(wav_t, n_fft=2048, hop_size=hop_size, win_size=2048)
            # Align exact frame count across all 4 tensors
            t_min = min(feats.shape[0], pitch.shape[0], spec.shape[1], n_frames)
            wav_t = wav_t[: t_min * hop_size].contiguous()
            feats = feats[:t_min].contiguous()
            pitch = pitch[:t_min].contiguous()
            pitchf = pitchf[:t_min].contiguous()
            spec = spec[:, :t_min].contiguous()

            out_pt = work_dir / f"clip_{i:04d}.pt"
            torch.save(
                {
                    "wav": wav_t,
                    "spec": spec,
                    "phone": feats,
                    "pitch": pitch,
                    "pitchf": pitchf,
                },
                str(out_pt),
            )
            clip_files.append(out_pt)
            total_frames += t_min

            _emit(
                "features",
                0.18 + 0.17 * ((i + 1) / len(all_clips)),
                f"Trich xuat dac trung: {i + 1}/{len(all_clips)} doan ({total_frames} khung)",
            )
    finally:
        # Free ContentVec & RMVPE completely before training to leave full 4 GB VRAM for fine-tuning
        del content_enc
        del rmvpe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not clip_files:
        raise ValueError("Khong co doan nao du dai >= 0.4 giay sau khi trich xuat dac trung.")

    return PreparedDataset(
        work_dir=work_dir,
        sample_rate=sample_rate,
        hop_size=hop_size,
        clip_files=clip_files,
        total_speech_sec=total_speech_sec,
        total_frames=total_frames,
    )
