"""Layer 1 (CPU): Real-time Noise Suppression (RNNoise) + Silero VAD/RMS Gate for Vietnamese.

Designed to run strictly on CPU with < 5 ms processing overhead per block:
- RNNoise removes laptop fan and mechanical keyboard noise so F0 pitch extraction
  does not break Vietnamese tones (especially dau hoi / dau nga).
- Silero VAD (ONNX CPU) + RMS threshold with configurable hangover (default 200 ms)
  avoids chopping off Vietnamese closed final consonants (-p, -t, -c, -ch).
- When silent, signals the pipeline to skip GPU inference and outputs clean zeros
  with a short fade-out to avoid audible clicks/pops.
"""

from __future__ import annotations

import ctypes
import time
from dataclasses import dataclass

import numpy as np
import soxr
import torch
from pyrnnoise import rnnoise as _rnnoise
from silero_vad import load_silero_vad

from core.config import PreprocessConfig

RNNOISE_SR = int(_rnnoise.SAMPLE_RATE)       # 48000 Hz
RNNOISE_FRAME = int(_rnnoise.FRAME_SIZE)     # 480 samples (10 ms @ 48 kHz)
SILERO_SR = 16000
SILERO_FRAME = 512                           # 32 ms @ 16 kHz


@dataclass
class PreprocessResult:
    """Output of Layer 1 preprocessing for a single audio block."""

    audio: np.ndarray       # Mono float32 audio in [-1, 1], same length as input
    is_speech: bool         # True if voice active or inside Vietnamese hangover window
    rms_db: float           # Block loudness in dBFS
    vad_prob: float         # Peak Silero VAD probability across sub-frames
    rnnoise_prob: float     # Mean RNNoise voice probability across 10ms frames
    denoise_ms: float       # Wall-clock time spent in denoiser (ms)
    vad_ms: float           # Wall-clock time spent in VAD/RMS gate (ms)


def compute_rms_db(audio: np.ndarray, eps: float = 1e-10) -> float:
    """Compute RMS level in dBFS for float32 audio in [-1, 1]."""
    if audio.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(audio * audio, dtype=np.float64)))
    return float(20.0 * np.log10(max(rms, eps)))


class RNNoiseDenoiser:
    """Low-latency C-level RNNoise streaming denoiser (10 ms native frames at 48 kHz).

    Calls `librnnoise` directly via ctypes without FFmpeg/av graph overhead.
    Maintains a tiny residual FIFO so arbitrary block sizes produce zero padding
    glitches; blocks whose length is a multiple of 480 samples at 48 kHz incur
    0 extra samples of buffering delay.
    """

    def __init__(self, sample_rate: int = 48000) -> None:
        self.sample_rate = int(sample_rate)
        self._state = _rnnoise.create()
        self._in_buf = np.empty(0, dtype=np.float32)
        self._out_buf = np.empty(0, dtype=np.float32)
        self._frame_buf = np.empty(RNNOISE_FRAME, dtype=np.float32)
        self._ptr = self._frame_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        # Resamplers only if input sample rate != 48 kHz
        self._resamp_to_48k = (
            soxr.ResampleStream(self.sample_rate, RNNOISE_SR, 1, dtype="float32", quality="LQ")
            if self.sample_rate != RNNOISE_SR
            else None
        )
        self._resamp_from_48k = (
            soxr.ResampleStream(RNNOISE_SR, self.sample_rate, 1, dtype="float32", quality="LQ")
            if self.sample_rate != RNNOISE_SR
            else None
        )

    def reset(self) -> None:
        if self._state is not None:
            _rnnoise.destroy(self._state)
        self._state = _rnnoise.create()
        self._in_buf = np.empty(0, dtype=np.float32)
        self._out_buf = np.empty(0, dtype=np.float32)
        if self._resamp_to_48k is not None:
            self._resamp_to_48k.clear()
            self._resamp_from_48k.clear()

    def close(self) -> None:
        if getattr(self, "_state", None) is not None:
            _rnnoise.destroy(self._state)
            self._state = None

    def __del__(self) -> None:
        self.close()

    def _process_48k(self, x48: np.ndarray) -> tuple[np.ndarray, float]:
        if self._in_buf.size > 0:
            buf = np.concatenate((self._in_buf, x48))
        else:
            buf = x48

        n_frames = buf.size // RNNOISE_FRAME
        rem = buf.size - n_frames * RNNOISE_FRAME

        if n_frames == 0:
            self._in_buf = buf.copy()
            return np.empty(0, dtype=np.float32), 0.0

        out = np.empty(n_frames * RNNOISE_FRAME, dtype=np.float32)
        probs_sum = 0.0
        scale_up = np.float32(32768.0)
        scale_down = np.float32(1.0 / 32768.0)

        for i in range(n_frames):
            start = i * RNNOISE_FRAME
            end = start + RNNOISE_FRAME
            np.multiply(buf[start:end], scale_up, out=self._frame_buf)
            prob = _rnnoise.lib.rnnoise_process_frame(self._state, self._ptr, self._ptr)
            probs_sum += float(prob)
            np.multiply(self._frame_buf, scale_down, out=out[start:end])

        self._in_buf = buf[n_frames * RNNOISE_FRAME :].copy() if rem > 0 else np.empty(0, dtype=np.float32)
        return out, probs_sum / n_frames

    def process(self, chunk: np.ndarray) -> tuple[np.ndarray, float]:
        """Denoise mono float32 chunk and return (denoised_same_len, mean_speech_prob)."""
        x = np.ascontiguousarray(chunk, dtype=np.float32).reshape(-1)
        n_in = x.size
        if n_in == 0:
            return x, 0.0

        if self._resamp_to_48k is None:
            out_chunk, prob = self._process_48k(x)
        else:
            x48 = self._resamp_to_48k.resample_chunk(x, last=False)
            y48, prob = self._process_48k(x48)
            out_chunk = (
                self._resamp_from_48k.resample_chunk(y48, last=False)
                if y48.size > 0
                else np.empty(0, dtype=np.float32)
            )

        if self._out_buf.size > 0:
            self._out_buf = np.concatenate((self._out_buf, out_chunk))
        else:
            self._out_buf = out_chunk

        if self._out_buf.size >= n_in:
            result = self._out_buf[:n_in].copy()
            self._out_buf = self._out_buf[n_in:].copy() if self._out_buf.size > n_in else np.empty(0, dtype=np.float32)
            return result, prob

        # Startup pre-fill (< 10 ms at first block when n_in % 480 != 0)
        pad = n_in - self._out_buf.size
        result = np.concatenate((np.zeros(pad, dtype=np.float32), self._out_buf))
        self._out_buf = np.empty(0, dtype=np.float32)
        return result, prob


class VietnameseVADGate:
    """Silero VAD (ONNX CPU) + RMS gate with hangover tailored for Vietnamese final stops."""

    def __init__(self, sample_rate: int, cfg: PreprocessConfig) -> None:
        self.sample_rate = int(sample_rate)
        self.cfg = cfg

        self._model = load_silero_vad(onnx=True)
        # Warm up ONNX session once to avoid first-frame latency spike
        _ = self._model(torch.zeros(SILERO_FRAME, dtype=torch.float32), SILERO_SR)
        self._model.reset_states()

        self._resamp_16k = (
            soxr.ResampleStream(self.sample_rate, SILERO_SR, 1, dtype="float32", quality="LQ")
            if self.sample_rate != SILERO_SR
            else None
        )
        self._vad_buf = np.empty(0, dtype=np.float32)
        self._hangover_samples = 0
        self._was_speech = False
        self._last_prob = 0.0

    def reset(self) -> None:
        self._model.reset_states()
        if self._resamp_16k is not None:
            self._resamp_16k.clear()
        self._vad_buf = np.empty(0, dtype=np.float32)
        self._hangover_samples = 0
        self._was_speech = False
        self._last_prob = 0.0

    def _run_silero(self, chunk: np.ndarray) -> float:
        if self._resamp_16k is not None:
            x16 = self._resamp_16k.resample_chunk(chunk, last=False)
        else:
            x16 = chunk

        if self._vad_buf.size > 0:
            buf = np.concatenate((self._vad_buf, x16))
        else:
            buf = x16

        n_frames = buf.size // SILERO_FRAME
        if n_frames == 0:
            self._vad_buf = buf.copy()
            return self._last_prob

        max_prob = 0.0
        for i in range(n_frames):
            frame = buf[i * SILERO_FRAME : (i + 1) * SILERO_FRAME]
            prob = float(self._model(torch.from_numpy(frame), SILERO_SR).item())
            if prob > max_prob:
                max_prob = prob

        rem = buf.size - n_frames * SILERO_FRAME
        self._vad_buf = buf[n_frames * SILERO_FRAME :].copy() if rem > 0 else np.empty(0, dtype=np.float32)
        self._last_prob = max_prob
        return max_prob

    def process(self, chunk: np.ndarray) -> tuple[np.ndarray, bool, float, float]:
        """Evaluate RMS + Silero VAD with hangover & click-free fades.

        Returns:
            (gated_audio, is_speech, rms_db, vad_prob)
        """
        rms_db = compute_rms_db(chunk)
        if not self.cfg.vad_enabled:
            self._was_speech = True
            return chunk, True, rms_db, 1.0

        vad_prob = self._run_silero(chunk)
        detected = (vad_prob >= self.cfg.vad_threshold) and (rms_db >= self.cfg.rms_threshold_db)

        hangover_total = int(self.sample_rate * self.cfg.vad_hangover_ms / 1000.0)
        if detected:
            self._hangover_samples = hangover_total
            is_speech = True
        elif self._hangover_samples > 0:
            self._hangover_samples = max(0, self._hangover_samples - chunk.size)
            is_speech = True
        else:
            is_speech = False

        fade_len = min(chunk.size, max(1, int(self.sample_rate * self.cfg.silence_fade_ms / 1000.0)))

        if is_speech:
            out = chunk.copy()
            if not self._was_speech and fade_len > 1:
                # Soft fade-in on silence -> speech transition
                fade_in = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
                out[:fade_len] *= fade_in
            self._was_speech = True
            return out, True, rms_db, vad_prob

        # Speech -> silence transition: short fade-out to prevent pop, then pure zeros
        if self._was_speech and fade_len > 1:
            out = np.zeros_like(chunk)
            fade_out = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
            out[:fade_len] = chunk[:fade_len] * fade_out
            self._was_speech = False
            return out, False, rms_db, vad_prob

        self._was_speech = False
        return np.zeros_like(chunk), False, rms_db, vad_prob


class Layer1Preprocessor:
    """Unified Layer 1 CPU pipeline: RNNoise -> Silero VAD + RMS + Hangover."""

    def __init__(self, sample_rate: int, cfg: PreprocessConfig) -> None:
        self.sample_rate = int(sample_rate)
        self.cfg = cfg
        self.denoiser = RNNoiseDenoiser(sample_rate=self.sample_rate)
        self.vad = VietnameseVADGate(sample_rate=self.sample_rate, cfg=cfg)

    def reset(self) -> None:
        self.denoiser.reset()
        self.vad.reset()

    def close(self) -> None:
        self.denoiser.close()

    def process(self, chunk: np.ndarray) -> PreprocessResult:
        x = np.ascontiguousarray(chunk, dtype=np.float32).reshape(-1)

        t0 = time.perf_counter()
        if self.cfg.denoise_backend.lower() == "rnnoise":
            denoised, rnnoise_prob = self.denoiser.process(x)
        else:
            denoised, rnnoise_prob = x, 0.0
        t1 = time.perf_counter()

        gated, is_speech, rms_db, vad_prob = self.vad.process(denoised)
        t2 = time.perf_counter()

        return PreprocessResult(
            audio=gated,
            is_speech=is_speech,
            rms_db=rms_db,
            vad_prob=vad_prob,
            rnnoise_prob=rnnoise_prob,
            denoise_ms=(t1 - t0) * 1000.0,
            vad_ms=(t2 - t1) * 1000.0,
        )
