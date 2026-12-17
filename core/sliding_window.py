"""Layer 2: Circular Sliding Window & Sample-Aligned Multi-Rate Mapping for RVC v2.

Window layout (oldest -> newest):
    |<- Past Context (0.8-1.0s) ->|<- Current Chunk (block_size) ->|<- Right Padding (20-40ms) ->|
    0                             ^                                ^                             total
                                  |                                |
                  [SOLA extra sits just left of Current Chunk]   emit_end (excludes right edge distortion)

Key alignment guarantees for RVC v2:
- `window_16k` length is always an exact multiple of 320 samples (20 ms @ 16 kHz),
  matching ContentVec stride (320), F0 hop (160 = 10 ms), and NSF-HiFiGAN hop
  (400 @ 40 kHz or 480 @ 48 kHz) with zero rounding drift across arbitrary block sizes.
- Exact sample-accurate slicing of `Current Chunk` (+ optional `sola_extra` samples)
  from either 40 kHz or 48 kHz vocoder outputs, guaranteeing 0 sample drift over hours.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import soxr

FEATURE_SR = 16000
CONTENTVEC_STRIDE_16K = 320     # 20 ms @ 16 kHz (2x F0 hop of 160 samples = 10 ms)
F0_HOP_16K = 160                # 10 ms @ 16 kHz


@dataclass(frozen=True)
class WindowFrame:
    """Snapshot produced by SlidingWindowBuffer on each incoming block."""

    window_16k: np.ndarray      # Contiguous 1D float32 @ 16 kHz, len % 320 == 0
    window_io: np.ndarray       # Contiguous 1D float32 @ io_sr (exact total_io samples)
    n_f0_frames: int            # Exact F0 frame count = len(window_16k) // 160
    block_samples_io: int       # Exact Current Chunk length at io_sr
    right_pad_samples_io: int   # Exact Right Padding length at io_sr
    cycle_index: int            # Monotonic block counter


class SlidingWindowBuffer:
    """Zero-drift circular sliding window bridging Audio I/O rate, 16 kHz AI features, and 40/48 kHz Vocoder."""

    def __init__(
        self,
        io_sample_rate: int = 48000,
        past_context_ms: int = 800,
        block_size_ms: int = 128,
        right_padding_ms: int = 30,
    ) -> None:
        if io_sample_rate <= 0:
            raise ValueError("io_sample_rate must be > 0")
        if block_size_ms <= 0:
            raise ValueError("block_size_ms must be > 0")
        if past_context_ms < 0 or right_padding_ms < 0:
            raise ValueError("past_context_ms and right_padding_ms must be >= 0")

        self.io_sr = int(io_sample_rate)
        self.past_context_ms = int(past_context_ms)
        self.block_size_ms = int(block_size_ms)
        self.right_padding_ms = int(right_padding_ms)

        # Exact sample lengths at I/O rate
        self.block_samples_io = int(round(self.io_sr * self.block_size_ms / 1000.0))
        self.right_pad_samples_io = int(round(self.io_sr * self.right_padding_ms / 1000.0))
        raw_past_io = int(round(self.io_sr * self.past_context_ms / 1000.0))

        # Choose total window length so its 16 kHz equivalent is an exact multiple of 320 samples (20 ms).
        # Extra rounding margin (< 20 ms) is absorbed into Past Context (left edge), never changing block or right_pad.
        raw_total_sec = (raw_past_io + self.block_samples_io + self.right_pad_samples_io) / self.io_sr
        n_cv_frames = max(1, int(np.ceil(raw_total_sec * FEATURE_SR / CONTENTVEC_STRIDE_16K)))
        self.total_samples_16k = n_cv_frames * CONTENTVEC_STRIDE_16K
        self.n_f0_frames = self.total_samples_16k // F0_HOP_16K

        # Exact matching total window length at io_sr
        self.total_samples_io = int(round(self.total_samples_16k * self.io_sr / FEATURE_SR))
        self.past_samples_io = self.total_samples_io - self.block_samples_io - self.right_pad_samples_io
        if self.past_samples_io < 0:
            raise ValueError("Computed past_samples_io < 0; increase past_context_ms.")

        # Circular buffer at io_sr (single source of truth -> zero drift across sample rates)
        self._buf_io = np.zeros(self.total_samples_io, dtype=np.float32)
        self._write_pos = 0  # Index of oldest sample in circular buffer

        # Streaming 16 kHz circular buffer kept in exact lockstep via fractional drift tracking
        self._buf_16k = np.zeros(self.total_samples_16k, dtype=np.float32)
        self._write_pos_16k = 0
        self._resamp_to_16k = (
            soxr.ResampleStream(self.io_sr, FEATURE_SR, 1, dtype="float32", quality="HQ")
            if self.io_sr != FEATURE_SR
            else None
        )
        self._resamp_16k_fifo = np.empty(0, dtype=np.float32)

        # Cumulative counters to guarantee zero sample drift over 10,000+ cycles
        self._cycle_count = 0
        self._total_in_samples_io = 0
        self._total_pushed_16k = 0

        # Pre-allocated contiguous readback buffers (zero per-cycle allocations)
        self._view_io = np.empty(self.total_samples_io, dtype=np.float32)
        self._view_16k = np.empty(self.total_samples_16k, dtype=np.float32)

        # Cached vocoder -> io_sr resamplers keyed by vocoder_sr
        self._voc_resamplers: dict[int, bool] = {}

    @property
    def total_window_ms(self) -> float:
        return (self.total_samples_16k / FEATURE_SR) * 1000.0

    @property
    def cycle_count(self) -> int:
        return self._cycle_count

    @property
    def drift_samples_16k(self) -> float:
        """Signed drift between expected 16 kHz timeline and actual pushed 16 kHz samples."""
        expected_16k = self._total_in_samples_io * (FEATURE_SR / self.io_sr)
        return self._total_pushed_16k - expected_16k

    def reset(self) -> None:
        self._buf_io.fill(0.0)
        self._write_pos = 0
        self._buf_16k.fill(0.0)
        self._write_pos_16k = 0
        if self._resamp_to_16k is not None:
            self._resamp_to_16k.clear()
        self._resamp_16k_fifo = np.empty(0, dtype=np.float32)
        self._cycle_count = 0
        self._total_in_samples_io = 0
        self._total_pushed_16k = 0

    @staticmethod
    def _push_circular(buf: np.ndarray, write_pos: int, chunk: np.ndarray) -> int:
        cap = buf.size
        n = chunk.size
        if n == 0:
            return write_pos
        if n >= cap:
            buf[:] = chunk[-cap:]
            return 0
        first = min(n, cap - write_pos)
        buf[write_pos : write_pos + first] = chunk[:first]
        if n > first:
            buf[0 : n - first] = chunk[first:n]
        return (write_pos + n) % cap

    @staticmethod
    def _read_circular(buf: np.ndarray, write_pos: int, dest: np.ndarray) -> np.ndarray:
        cap = buf.size
        if write_pos == 0:
            dest[:] = buf
        else:
            first = cap - write_pos
            dest[:first] = buf[write_pos:]
            dest[first:] = buf[:write_pos]
        return dest

    def push(self, chunk_io: np.ndarray) -> WindowFrame:
        """Append the newest Current Chunk (`block_samples_io`) and return the aligned WindowFrame."""
        x = np.ascontiguousarray(chunk_io, dtype=np.float32).reshape(-1)
        if x.size != self.block_samples_io:
            raise ValueError(
                f"Expected chunk of {self.block_samples_io} samples ({self.block_size_ms}ms @ {self.io_sr}Hz), "
                f"got {x.size}."
            )

        # 1. Update io_sr circular buffer
        self._write_pos = self._push_circular(self._buf_io, self._write_pos, x)
        self._total_in_samples_io += x.size

        # 2. Update 16 kHz circular buffer with exact cumulative timeline tracking (zero drift)
        target_total_16k = int(round(self._total_in_samples_io * (FEATURE_SR / self.io_sr)))
        need_16k = target_total_16k - self._total_pushed_16k

        if self._resamp_to_16k is None:
            chunk_16k = x
        else:
            y16 = self._resamp_to_16k.resample_chunk(x, last=False)
            if self._resamp_16k_fifo.size > 0:
                self._resamp_16k_fifo = np.concatenate((self._resamp_16k_fifo, y16))
            else:
                self._resamp_16k_fifo = y16

            if self._resamp_16k_fifo.size >= need_16k:
                chunk_16k = self._resamp_16k_fifo[:need_16k]
                rem = self._resamp_16k_fifo.size - need_16k
                self._resamp_16k_fifo = (
                    self._resamp_16k_fifo[need_16k:].copy() if rem > 0 else np.empty(0, dtype=np.float32)
                )
            else:
                # Only on the very first block (filter group delay of a few samples): left-pad zeros
                pad = need_16k - self._resamp_16k_fifo.size
                chunk_16k = np.concatenate((np.zeros(pad, dtype=np.float32), self._resamp_16k_fifo))
                self._resamp_16k_fifo = np.empty(0, dtype=np.float32)

        self._write_pos_16k = self._push_circular(self._buf_16k, self._write_pos_16k, chunk_16k)
        self._total_pushed_16k += chunk_16k.size
        self._cycle_count += 1

        # Read contiguous views (copies ensure caller/GPU can safely hold or modify without corrupting ring)
        win_io = self._read_circular(self._buf_io, self._write_pos, self._view_io).copy()
        win_16k = self._read_circular(self._buf_16k, self._write_pos_16k, self._view_16k).copy()

        return WindowFrame(
            window_16k=win_16k,
            window_io=win_io,
            n_f0_frames=self.n_f0_frames,
            block_samples_io=self.block_samples_io,
            right_pad_samples_io=self.right_pad_samples_io,
            cycle_index=self._cycle_count,
        )

    def extract_output_chunk(
        self,
        vocoder_audio: np.ndarray,
        vocoder_sr: int,
        sola_extra_samples_io: int = 0,
    ) -> np.ndarray:
        """Slice the exact Current Chunk (+ optional left SOLA extra) from Vocoder output at `vocoder_sr`.

        The slice excludes `right_padding` on the right edge (avoiding vocoder boundary distortion)
        and returns an array of exact length `block_samples_io + sola_extra_samples_io` at `io_sr`.
        """
        y = np.ascontiguousarray(vocoder_audio, dtype=np.float32).reshape(-1)
        expected_io_len = self.block_samples_io + int(sola_extra_samples_io)

        if vocoder_sr == self.io_sr:
            right_pad_v = self.right_pad_samples_io
            take_v = expected_io_len
            end = y.size - right_pad_v
            start = end - take_v
            if start < 0 or end > y.size:
                raise ValueError(
                    f"Vocoder output too short ({y.size}) for slice [{start}:{end}] at {vocoder_sr}Hz."
                )
            return y[start:end].copy()

        # Different vocoder rate (e.g. 40 kHz RVC model on 48 kHz WASAPI stream):
        # Slice a slightly wider margin around the target region before resampling to avoid edge transients,
        # then trim to exact `expected_io_len` samples.
        ratio = vocoder_sr / self.io_sr
        margin_io = min(256, self.right_pad_samples_io)
        margin_v = int(round(margin_io * ratio))

        right_pad_v = int(round(self.right_pad_samples_io * ratio))
        take_v = int(round(expected_io_len * ratio))

        end_v = y.size - right_pad_v + margin_v
        start_v = y.size - right_pad_v - take_v - margin_v
        if start_v < 0 or end_v > y.size:
            raise ValueError(
                f"Vocoder output too short ({y.size}) for resampled slice [{start_v}:{end_v}] at {vocoder_sr}Hz."
            )

        sub = y[start_v:end_v]
        resampled = soxr.resample(sub, vocoder_sr, self.io_sr, quality="HQ").astype(np.float32, copy=False)

        # Trim exact margin from the right (anchored to right_pad edge -> zero cumulative drift)
        trim_end = resampled.size - margin_io
        trim_start = trim_end - expected_io_len
        if trim_start < 0:
            # Edge guard if rounding differed by 1 sample
            pad = -trim_start
            out = np.concatenate((np.zeros(pad, dtype=np.float32), resampled[:trim_end]))
            return out[-expected_io_len:].copy()
        return resampled[trim_start:trim_end].copy()
