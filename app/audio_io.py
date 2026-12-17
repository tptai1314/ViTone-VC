"""Layer 1 (CPU): Windows WASAPI/ASIO Low-Latency Audio I/O & Lock-Free SPSC Ring Buffer.

Architecture:
    [WASAPI InputStream callback (CPU)]
          │  write() - non-blocking, zero lock
          ▼
    [LockFreeRingBuffer (in_ring)]
          │  read(block_size)
          ▼
    [Worker Thread: Layer 1 Preprocess -> (Future: Layer 2-4 RVC + SOLA)]
          │  write() - non-blocking
          ▼
    [LockFreeRingBuffer (out_ring / monitor_ring)]
          │  read_into() - non-blocking, zero allocation
          ▼
    [WASAPI OutputStream callback (VB-Cable / Speakers) + Optional Monitor]
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import sounddevice as sd

from app.devices import AudioDeviceInfo, find_virtual_mic_outputs, list_low_latency_devices
from core.config import AppConfig
from core.preprocess import Layer1Preprocessor, PreprocessResult


class LockFreeRingBuffer:
    """Single-producer single-consumer (SPSC) lock-free ring buffer for float32 audio.

    Uses monotonic integer read/write cursors (atomic under CPython GIL) and a
    pre-allocated contiguous NumPy buffer so real-time audio callbacks never block
    on locks or perform heap allocations.
    """

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be > 0")
        self.capacity = int(capacity)
        self._buf = np.zeros(self.capacity, dtype=np.float32)
        self._write_pos = 0
        self._read_pos = 0
        self.overruns = 0
        self.underruns = 0

    @property
    def available_read(self) -> int:
        return self._write_pos - self._read_pos

    @property
    def available_write(self) -> int:
        return self.capacity - (self._write_pos - self._read_pos)

    def clear(self) -> None:
        self._read_pos = self._write_pos

    def write(self, data: np.ndarray) -> int:
        """Write 1D float32 samples into the ring buffer. Drops newest overflow on overrun."""
        n = data.size
        if n == 0:
            return 0
        free = self.available_write
        if n > free:
            self.overruns += 1
            n = free
            if n == 0:
                return 0

        start = self._write_pos % self.capacity
        first = min(n, self.capacity - start)
        self._buf[start : start + first] = data[:first]
        if n > first:
            self._buf[0 : n - first] = data[first:n]

        self._write_pos += n
        return n

    def read(self, n: int) -> np.ndarray | None:
        """Read exactly `n` samples as a new 1D float32 array, or return None if unavailable."""
        if self.available_read < n:
            return None
        out = np.empty(n, dtype=np.float32)
        self.read_into(out)
        return out

    def read_into(self, dest: np.ndarray) -> bool:
        """Read `dest.size` samples directly into `dest` (zero allocation).

        If insufficient data is available, fills `dest` with zeros, increments
        `underruns`, and returns False.
        """
        n = dest.size
        avail = self.available_read
        if avail < n:
            self.underruns += 1
            dest.fill(0.0)
            return False

        start = self._read_pos % self.capacity
        first = min(n, self.capacity - start)
        dest[:first] = self._buf[start : start + first]
        if n > first:
            dest[first:n] = self._buf[0 : n - first]

        self._read_pos += n
        return True


@dataclass
class AudioStats:
    """Real-time telemetry snapshot exposed to CLI / GUI HUD."""

    input_device: str = ""
    output_device: str = ""
    sample_rate: int = 48000
    block_size: int = 6144
    input_hw_latency_ms: float = 0.0
    output_hw_latency_ms: float = 0.0
    denoise_ms: float = 0.0
    vad_ms: float = 0.0
    inference_ms: float = 0.0
    total_worker_ms: float = 0.0
    rms_db: float = -120.0
    vad_prob: float = 0.0
    is_speech: bool = False
    blocks_processed: int = 0
    skipped_gpu_blocks: int = 0
    in_overruns: int = 0
    out_underruns: int = 0

    @property
    def estimated_e2e_ms(self) -> float:
        block_ms = (self.block_size / max(1, self.sample_rate)) * 1000.0
        return block_ms + self.total_worker_ms + self.input_hw_latency_ms + self.output_hw_latency_ms


def resolve_low_latency_device(
    spec: str | int | None,
    is_input: bool,
    preferred_host_apis: tuple[str, ...] = ("Windows WASAPI", "ASIO"),
    prefer_virtual_output: bool = False,
) -> AudioDeviceInfo:
    """Resolve an input or output device strictly within WASAPI/ASIO host APIs."""
    devices = list_low_latency_devices(preferred_host_apis)
    candidates = [
        d for d in devices if (d.max_input_channels > 0 if is_input else d.max_output_channels > 0)
    ]
    if not candidates:
        kind = "input" if is_input else "output"
        raise RuntimeError(f"Khong tim thay thiet bi {kind} nao thuoc {preferred_host_apis}.")

    if isinstance(spec, int):
        for d in candidates:
            if d.index == spec:
                return d
        raise ValueError(f"Device index {spec} khong ton tai hoac khong thuoc WASAPI/ASIO.")

    if isinstance(spec, str) and spec.strip():
        needle = spec.strip().lower()
        for d in candidates:
            if needle in d.name.lower():
                return d
        raise ValueError(f"Khong tim thay thiet bi WASAPI/ASIO khop voi '{spec}'.")

    # Auto-select best default
    if not is_input and prefer_virtual_output:
        virtuals = find_virtual_mic_outputs(preferred_host_apis)
        if virtuals:
            return virtuals[0]

    # Prefer Windows default device for WASAPI if present
    host_apis = sd.query_hostapis()
    for api_name in preferred_host_apis:
        for h in host_apis:
            if h["name"].lower() == api_name.lower():
                default_idx = h["default_input_device"] if is_input else h["default_output_device"]
                for d in candidates:
                    if d.index == default_idx:
                        return d

    return candidates[0]


# Type alias: receives Layer 1 PreprocessResult -> returns (processed_audio, inference_ms)
BlockCallback = Callable[[PreprocessResult], tuple[np.ndarray, float]]


class WasapiAudioEngine:
    """Dual-stream WASAPI audio engine decoupling CPU Audio I/O from AI Worker Thread."""

    def __init__(
        self,
        cfg: AppConfig,
        block_processor: BlockCallback | None = None,
        prefer_virtual_output: bool = True,
    ) -> None:
        self.cfg = cfg
        self.sample_rate = int(cfg.audio.sample_rate)
        self.block_size = int(round(self.sample_rate * cfg.layer2_window.block_size_ms / 1000.0))
        self.prefer_virtual_output = prefer_virtual_output

        self.preprocessor = Layer1Preprocessor(self.sample_rate, cfg.layer1_preprocess)
        self._block_processor = block_processor

        # Ring buffers hold ~6 blocks to absorb OS jitter without unbounded latency
        ring_cap = max(self.block_size * 6, self.sample_rate)
        self._in_ring = LockFreeRingBuffer(ring_cap)
        self._out_ring = LockFreeRingBuffer(ring_cap)
        self._mon_ring = LockFreeRingBuffer(ring_cap)

        self._in_stream: sd.InputStream | None = None
        self._out_stream: sd.OutputStream | None = None
        self._mon_stream: sd.OutputStream | None = None

        self._stop_event = threading.Event()
        self._data_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

        self._stats = AudioStats(sample_rate=self.sample_rate, block_size=self.block_size)
        self._stats_lock = threading.Lock()
        self._out_scratch = np.zeros(2048, dtype=np.float32)
        self._mon_scratch = np.zeros(2048, dtype=np.float32)
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    def get_stats(self) -> AudioStats:
        with self._stats_lock:
            s = AudioStats(**self._stats.__dict__)
        s.in_overruns = self._in_ring.overruns
        s.out_underruns = self._out_ring.underruns
        return s

    def _build_extra_settings(self, dev: AudioDeviceInfo) -> sd.WasapiSettings | None:
        if dev.host_api.lower() == "windows wasapi":
            return sd.WasapiSettings(exclusive=self.cfg.audio.wasapi_exclusive)
        return None

    def _open_input_stream(self, dev: AudioDeviceInfo, io_block: int) -> sd.InputStream:
        extra = self._build_extra_settings(dev)
        # Prefer mono; fall back to stereo (downmixed in callback) if hardware requires 2ch
        for ch in (1, min(2, dev.max_input_channels)):
            try:
                return sd.InputStream(
                    device=dev.index,
                    samplerate=self.sample_rate,
                    blocksize=io_block,
                    channels=ch,
                    dtype="float32",
                    latency="low",
                    extra_settings=extra,
                    callback=self._input_callback,
                )
            except sd.PortAudioError:
                if ch == min(2, dev.max_input_channels):
                    raise
        raise RuntimeError("Khong the mo WASAPI InputStream.")

    def _open_output_stream(
        self,
        dev: AudioDeviceInfo,
        io_block: int,
        ring: LockFreeRingBuffer,
        is_monitor: bool = False,
    ) -> sd.OutputStream:
        extra = self._build_extra_settings(dev)
        out_ch = min(2, dev.max_output_channels)

        def _callback(outdata: np.ndarray, frames: int, _time_info: object, _status: sd.CallbackFlags) -> None:
            scratch = self._mon_scratch if is_monitor else self._out_scratch
            if scratch.size < frames:
                scratch = np.zeros(frames, dtype=np.float32)
                if is_monitor:
                    self._mon_scratch = scratch
                else:
                    self._out_scratch = scratch

            view = scratch[:frames]
            ring.read_into(view)
            if outdata.shape[1] == 1:
                outdata[:, 0] = view
            else:
                outdata[:, 0] = view
                outdata[:, 1] = view

        return sd.OutputStream(
            device=dev.index,
            samplerate=self.sample_rate,
            blocksize=io_block,
            channels=out_ch,
            dtype="float32",
            latency="low",
            extra_settings=extra,
            callback=_callback,
        )

    def _input_callback(
        self,
        indata: np.ndarray,
        frames: int,
        _time_info: object,
        _status: sd.CallbackFlags,
    ) -> None:
        if indata.shape[1] == 1:
            mono = indata[:, 0]
        else:
            mono = indata[:, 0]  # Channel 0 avoids phase cancellation on dual-mono USB mics
        self._in_ring.write(mono)
        # Wake worker every 10ms frame so RNNoise runs incrementally while accumulating block_size
        self._data_event.set()

    def _worker_loop(self) -> None:
        # Step size for incremental RNNoise denoising (10 ms @ sample_rate)
        step_samples = max(1, int(round(self.sample_rate * 0.010)))
        accum = np.empty(self.block_size, dtype=np.float32)
        accum_pos = 0
        last_denoise_tail_ms = 0.0
        rnnoise_prob_acc = 0.0
        rnnoise_steps = 0

        while not self._stop_event.is_set():
            avail = self._in_ring.available_read
            if avail < step_samples:
                self._data_event.wait(timeout=0.01)
                self._data_event.clear()
                continue

            # Drain available audio incrementally in small slices up to completing `block_size`
            need = self.block_size - accum_pos
            take = min(avail, need)
            raw_slice = self._in_ring.read(take)
            if raw_slice is None:
                continue

            t_dn0 = time.perf_counter()
            if self.cfg.layer1_preprocess.denoise_backend.lower() == "rnnoise":
                clean_slice, r_prob = self.preprocessor.denoiser.process(raw_slice)
                rnnoise_prob_acc += r_prob
                rnnoise_steps += 1
            else:
                clean_slice = raw_slice
            last_denoise_tail_ms = (time.perf_counter() - t_dn0) * 1000.0

            accum[accum_pos : accum_pos + take] = clean_slice
            accum_pos += take

            if accum_pos < self.block_size:
                continue

            # Full `block_size` is now already denoised! Run VAD + Inference immediately.
            block_clean = accum.copy()
            accum_pos = 0
            mean_rnnoise_prob = rnnoise_prob_acc / max(1, rnnoise_steps)
            rnnoise_prob_acc = 0.0
            rnnoise_steps = 0

            t_vad0 = time.perf_counter()
            gated, is_speech, rms_db, vad_prob = self.preprocessor.vad.process(block_clean)
            vad_ms = (time.perf_counter() - t_vad0) * 1000.0

            pre = PreprocessResult(
                audio=gated,
                is_speech=is_speech,
                rms_db=rms_db,
                vad_prob=vad_prob,
                rnnoise_prob=mean_rnnoise_prob,
                denoise_ms=last_denoise_tail_ms,
                vad_ms=vad_ms,
            )

            if not pre.is_speech:
                out_audio = pre.audio
                inf_ms = 0.0
                skipped = 1
            elif self._block_processor is not None:
                out_audio, inf_ms = self._block_processor(pre)
                skipped = 0
            else:
                out_audio = pre.audio
                inf_ms = 0.0
                skipped = 0

            # Critical-path latency added AFTER the last sample of the block arrived
            critical_worker_ms = last_denoise_tail_ms + vad_ms + inf_ms

            self._out_ring.write(out_audio)
            if self._mon_stream is not None:
                self._mon_ring.write(out_audio)

            with self._stats_lock:
                self._stats.denoise_ms = pre.denoise_ms
                self._stats.vad_ms = pre.vad_ms
                self._stats.inference_ms = inf_ms
                self._stats.total_worker_ms = critical_worker_ms
                self._stats.rms_db = pre.rms_db
                self._stats.vad_prob = pre.vad_prob
                self._stats.is_speech = pre.is_speech
                self._stats.blocks_processed += 1
                self._stats.skipped_gpu_blocks += skipped

    def start(self) -> AudioStats:
        """Start WASAPI input/output streams and the background processing worker."""
        if self._running:
            return self.get_stats()

        preferred = tuple(self.cfg.audio.preferred_host_apis)
        in_dev = resolve_low_latency_device(self.cfg.audio.input_device, is_input=True, preferred_host_apis=preferred)
        out_dev = resolve_low_latency_device(
            self.cfg.audio.output_device,
            is_input=False,
            preferred_host_apis=preferred,
            prefer_virtual_output=self.prefer_virtual_output,
        )

        # Small 10 ms OS hardware callback (480 samples @ 48 kHz) keeps WASAPI latency minimal
        io_block = int(round(self.sample_rate * 0.010))

        self._in_ring.clear()
        self._out_ring.clear()
        self._mon_ring.clear()
        self.preprocessor.reset()

        # Pre-prime output ring with 1 block + 40ms jitter cushion to prevent startup underruns
        prime_samples = self.block_size + int(round(self.sample_rate * 0.040))
        self._out_ring.write(np.zeros(prime_samples, dtype=np.float32))

        self._in_stream = self._open_input_stream(in_dev, io_block)
        self._out_stream = self._open_output_stream(out_dev, io_block, self._out_ring, is_monitor=False)

        if self.cfg.audio.enable_monitor:
            mon_dev = resolve_low_latency_device(
                self.cfg.audio.monitor_device,
                is_input=False,
                preferred_host_apis=preferred,
                prefer_virtual_output=False,
            )
            if mon_dev.index != out_dev.index:
                self._mon_ring.write(np.zeros(prime_samples, dtype=np.float32))
                self._mon_stream = self._open_output_stream(mon_dev, io_block, self._mon_ring, is_monitor=True)

        self._stop_event.clear()
        self._data_event.clear()
        self._worker_thread = threading.Thread(target=self._worker_loop, name="RVC-AudioWorker", daemon=True)
        self._worker_thread.start()

        self._in_stream.start()
        self._out_stream.start()
        if self._mon_stream is not None:
            self._mon_stream.start()

        with self._stats_lock:
            self._stats.input_device = f"[{in_dev.index}] {in_dev.name}"
            self._stats.output_device = f"[{out_dev.index}] {out_dev.name}"
            self._stats.input_hw_latency_ms = float(self._in_stream.latency) * 1000.0
            self._stats.output_hw_latency_ms = float(self._out_stream.latency) * 1000.0

        self._running = True
        return self.get_stats()

    def stop(self) -> None:
        if not self._running:
            return
        self._stop_event.set()
        self._data_event.set()

        for stream in (self._in_stream, self._out_stream, self._mon_stream):
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
        self._in_stream = None
        self._out_stream = None
        self._mon_stream = None

        if self._worker_thread is not None:
            self._worker_thread.join(timeout=1.0)
            self._worker_thread = None

        self._running = False

    def close(self) -> None:
        self.stop()
        self.preprocessor.close()
