"""Unified RVC v2 Real-time Engine wiring Layer 2 (Sliding Window) + Layer 3 (AI Core) + Layer 4 (SOLA).

Plugs directly into `app/audio_io.py` (`WasapiAudioEngine`) as a `block_processor`,
supporting:
- ContentVec 768-dim (PyTorch FP16 or ONNX Runtime CUDA FP16)
- Hot-switchable Pitch Extractor: FCPE (gaming ~4-10 ms) & RMVPE (high-accuracy tones ~15-28 ms)
- FAISS Index retrieval with Vietnamese-tuned `index_rate` & unvoiced consonant `protect`
- Authentic RVC v2 NSF-HiFiGAN (40 kHz / 48 kHz) in PyTorch FP16 or ONNX Runtime CUDA FP16
- True duration-preserving Formant Shift
- SOLA phase-aligned crossfade
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from core.config import AppConfig
from core.content_encoder import ContentVecEncoder
from core.faiss_index import FaissIndexRetriever
from core.pitch import F0Method, PitchExtractorManager, quantize_f0_rvc
from core.preprocess import PreprocessResult
from core.rvc_synthesizer import RVCSynthesizerRunner
from core.sliding_window import SlidingWindowBuffer, WindowFrame
from core.sola import SolaCrossfader

__all__ = [
    "InferenceMetrics",
    "RVCEngine",
    "SlidingWindowBuffer",
    "WindowFrame",
]


@dataclass
class InferenceMetrics:
    """Per-block latency & VRAM breakdown for Layer 2-4."""

    window_ms: float = 0.0
    content_ms: float = 0.0
    f0_ms: float = 0.0
    faiss_ms: float = 0.0
    vocoder_ms: float = 0.0
    sola_ms: float = 0.0
    total_gpu_ms: float = 0.0
    vram_allocated_mb: float = 0.0
    vram_reserved_mb: float = 0.0
    f0_method: str = "fcpe"
    backend: str = "pytorch"
    vocoder_sr: int = 40000


class RVCEngine:
    """End-to-end real-time RVC v2 inference engine (Layers 2, 3, and 4)."""

    def __init__(self, cfg: AppConfig, init_dummy_if_no_model: bool = False) -> None:
        self.cfg = cfg
        self.io_sr = int(cfg.audio.sample_rate)
        self.device = cfg.layer3_inference.device
        self.use_fp16 = cfg.layer3_inference.precision.lower() == "fp16"

        # Layer 2: Sliding Window
        self.window = SlidingWindowBuffer(
            io_sample_rate=self.io_sr,
            past_context_ms=cfg.layer2_window.past_context_ms,
            block_size_ms=cfg.layer2_window.block_size_ms,
            right_padding_ms=cfg.layer2_window.right_padding_ms,
        )

        # Layer 4: SOLA Crossfader
        self.sola = SolaCrossfader(
            sample_rate=self.io_sr,
            block_size_ms=cfg.layer2_window.block_size_ms,
            crossfade_ms=cfg.layer4_sola.extra_ms,
            search_ms=cfg.layer4_sola.search_ms,
            enabled=cfg.layer4_sola.enabled,
        )

        # Layer 3.1: ContentVec 768-dim
        self.content_encoder = ContentVecEncoder(
            model_dir=cfg.layer3_inference.content_encoder_path,
            device=self.device,
            use_fp16=self.use_fp16,
        )

        # Layer 3.2: Pitch Extractor (FCPE / RMVPE hot-switchable)
        self.pitch_manager = PitchExtractorManager(
            rmvpe_path="assets/weights/rmvpe.pt",
            device=self.device,
            use_fp16=self.use_fp16,
            default_method=cfg.layer3_inference.f0_method,  # type: ignore[arg-type]
        )

        # Layer 3.3: FAISS Index
        self.faiss_index = FaissIndexRetriever()

        # Layer 3.4: NSF-HiFiGAN Synthesizer
        self.synthesizer = RVCSynthesizerRunner(device=self.device, use_fp16=self.use_fp16)

        # Runtime mutable parameters (protected by lock for live GUI updates)
        self._param_lock = threading.Lock()
        self.f0_method: F0Method = cfg.layer3_inference.f0_method  # type: ignore[assignment]
        self.pitch_shift: float = float(cfg.layer3_inference.pitch_shift)
        self.formant_shift: float = float(cfg.layer3_inference.formant_shift)
        self.index_rate: float = float(cfg.layer3_inference.index_rate)
        self.protect: float = float(cfg.layer3_inference.protect)
        self.f0_min: float = float(cfg.layer3_inference.f0_min)
        self.f0_max: float = float(cfg.layer3_inference.f0_max)

        self._last_metrics = InferenceMetrics(f0_method=self.f0_method, backend=self.synthesizer.backend)
        self._was_silent = True

        # Auto-load configured voice model if present
        if cfg.layer3_inference.model_path and Path(cfg.layer3_inference.model_path).exists():
            self.load_voice_model(
                cfg.layer3_inference.model_path,
                cfg.layer3_inference.index_path or None,
                use_onnx=(cfg.layer3_inference.backend.lower() == "onnx"),
            )
        elif init_dummy_if_no_model:
            self.synthesizer.init_untrained(sr=40000)
            self.warmup()

    @property
    def is_ready(self) -> bool:
        return self.synthesizer.is_loaded

    def get_metrics(self) -> InferenceMetrics:
        with self._param_lock:
            return InferenceMetrics(**self._last_metrics.__dict__)

    def set_f0_method(self, method: F0Method) -> None:
        m = method.lower()
        if m not in ("fcpe", "rmvpe"):
            raise ValueError(f"Unsupported f0_method '{method}'. Use 'fcpe' or 'rmvpe'.")
        # Preload outside hot path so audio worker doesn't stall on first switch
        self.pitch_manager._get(m)  # type: ignore[arg-type]
        with self._param_lock:
            self.f0_method = m  # type: ignore[assignment]

    def update_params(
        self,
        *,
        pitch_shift: float | None = None,
        formant_shift: float | None = None,
        index_rate: float | None = None,
        protect: float | None = None,
    ) -> None:
        with self._param_lock:
            if pitch_shift is not None:
                self.pitch_shift = float(pitch_shift)
            if formant_shift is not None:
                self.formant_shift = float(formant_shift)
            if index_rate is not None:
                self.index_rate = float(np.clip(index_rate, 0.0, 1.0))
            if protect is not None:
                self.protect = float(np.clip(protect, 0.0, 0.5))

    def load_voice_model(
        self,
        model_path: str | Path,
        index_path: str | Path | None = None,
        use_onnx: bool = False,
    ) -> int:
        """Load a user-cloned RVC v2 `.pth` model (and optional `.index`), then warm up GPU."""
        path = Path(model_path)
        if use_onnx and path.suffix.lower() == ".onnx":
            sr = self.synthesizer.load_onnx(path)
        else:
            sr = self.synthesizer.load_pth(path)
            if use_onnx:
                onnx_cache = path.with_suffix(".fp16.onnx" if self.use_fp16 else ".onnx")
                if not onnx_cache.exists():
                    self.synthesizer.export_onnx(onnx_cache, n_frames=self.window.n_f0_frames)
                self.synthesizer.load_onnx(onnx_cache, sr=sr)

        if index_path and Path(index_path).exists():
            self.faiss_index.load(index_path)
        else:
            self.faiss_index.unload()

        self.reset()
        self.warmup()
        return sr

    def export_current_to_onnx(self, out_dir: str | Path = "assets/weights/onnx_cache") -> tuple[Path, Path]:
        """Export both ContentVec and loaded RVC v2 synthesizer to ONNX FP16."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        cv_onnx = out / ("contentvec_fp16.onnx" if self.use_fp16 else "contentvec_fp32.onnx")
        if not cv_onnx.exists():
            self.content_encoder.export_onnx(cv_onnx, sample_len=self.window.total_samples_16k)

        stem = self.synthesizer.model_path.stem if self.synthesizer.model_path else "rvc_v2"
        syn_onnx = out / f"{stem}_{'fp16' if self.use_fp16 else 'fp32'}.onnx"
        self.synthesizer.export_onnx(syn_onnx, n_frames=self.window.n_f0_frames)
        return cv_onnx, syn_onnx

    def reset(self) -> None:
        self.window.reset()
        self.sola.reset()
        self._was_silent = True

    @torch.inference_mode()
    def warmup(self, runs: int = 2) -> None:
        """Run dummy GPU passes to warm up cuDNN kernels & CUDA caching allocator."""
        if not self.synthesizer.is_loaded:
            return
        dummy_chunk = np.zeros(self.window.block_samples_io, dtype=np.float32)
        for _ in range(runs):
            _ = self.infer_chunk(dummy_chunk)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.reset()

    @torch.inference_mode()
    def infer_chunk(self, chunk_io: np.ndarray) -> tuple[np.ndarray, InferenceMetrics]:
        """Run full Layer 2 -> Layer 3 -> Layer 4 inference on one `block_size` chunk at `io_sr`."""
        with self._param_lock:
            f0_method = self.f0_method
            pitch_shift = self.pitch_shift
            formant_shift = self.formant_shift
            index_rate = self.index_rate
            protect = self.protect
            f0_min = self.f0_min
            f0_max = self.f0_max

        # --- Layer 2: Sliding Window ---
        t0 = time.perf_counter()
        frame = self.window.push(chunk_io)
        t_win = (time.perf_counter() - t0) * 1000.0

        wav_16k_t = torch.from_numpy(frame.window_16k)
        n_frames = frame.n_f0_frames

        # --- Layer 3.1: ContentVec 768-dim ---
        t_cv0 = time.perf_counter()
        feats = self.content_encoder.extract(wav_16k_t, target_frames=n_frames)
        t_cv = (time.perf_counter() - t_cv0) * 1000.0

        # --- Layer 3.2: Pitch Extractor (FCPE / RMVPE) ---
        t_f00 = time.perf_counter()
        pitch, pitchf = self.pitch_manager.extract(
            wav_16k_t,
            target_frames=n_frames,
            method=f0_method,
            pitch_shift=pitch_shift,
            f0_min=f0_min,
            f0_max=f0_max,
        )
        t_f0 = (time.perf_counter() - t_f00) * 1000.0

        # --- Layer 3.3: FAISS + Vietnamese index_rate & protect ---
        t_fx0 = time.perf_counter()
        feats = self.faiss_index.apply(feats, pitchf, index_rate=index_rate, protect=protect)
        t_fx = (time.perf_counter() - t_fx0) * 1000.0

        # --- Optional Duration-Preserving Formant Shift ---
        effective_voc_sr = self.synthesizer.sample_rate
        if abs(formant_shift) > 1e-3:
            ratio = float(2.0 ** (formant_shift / 12.0))
            scaled_frames = max(4, int(round(n_frames * ratio)))
            feats = F.interpolate(feats.transpose(1, 2), size=scaled_frames, mode="linear", align_corners=False).transpose(1, 2)
            pitchf_scaled = F.interpolate(pitchf.unsqueeze(1), size=scaled_frames, mode="nearest").squeeze(1)
            pitchf_scaled = torch.where(pitchf_scaled > 0.0, pitchf_scaled / ratio, pitchf_scaled)
            pitch, pitchf = quantize_f0_rvc(pitchf_scaled[0], f0_min=f0_min, f0_max=f0_max)
            effective_voc_sr = int(round(self.synthesizer.sample_rate * ratio))

        # --- Layer 3.4: NSF-HiFiGAN Vocoder ---
        t_voc0 = time.perf_counter()
        voc_audio = self.synthesizer.synthesize(feats, pitch, pitchf, sid=0)
        t_voc = (time.perf_counter() - t_voc0) * 1000.0

        # --- Layer 4: Extract Current Chunk + SOLA Crossfade ---
        t_sola0 = time.perf_counter()
        chunk_with_extra = self.window.extract_output_chunk(
            voc_audio,
            vocoder_sr=effective_voc_sr,
            sola_extra_samples_io=self.sola.extra_samples_needed,
        )
        sola_res = self.sola.process(chunk_with_extra)
        t_sola = (time.perf_counter() - t_sola0) * 1000.0

        vram_alloc = torch.cuda.memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
        vram_res = torch.cuda.memory_reserved() / (1024**2) if torch.cuda.is_available() else 0.0

        metrics = InferenceMetrics(
            window_ms=t_win,
            content_ms=t_cv,
            f0_ms=t_f0,
            faiss_ms=t_fx,
            vocoder_ms=t_voc,
            sola_ms=t_sola,
            total_gpu_ms=t_cv + t_f0 + t_fx + t_voc,
            vram_allocated_mb=vram_alloc,
            vram_reserved_mb=vram_res,
            f0_method=f0_method,
            backend=self.synthesizer.backend,
            vocoder_sr=self.synthesizer.sample_rate,
        )
        with self._param_lock:
            self._last_metrics = metrics
        return sola_res.audio, metrics

    def process_block(self, pre: PreprocessResult) -> tuple[np.ndarray, float]:
        """Callback interface for `WasapiAudioEngine` (`app/audio_io.py`)."""
        if not pre.is_speech or not self.synthesizer.is_loaded:
            # Keep SlidingWindow timeline advancing with zeros during silence, but skip GPU!
            self.window.push(pre.audio)
            if not self._was_silent:
                self.sola.reset()
                self._was_silent = True
            return pre.audio, 0.0

        self._was_silent = False
        out_audio, metrics = self.infer_chunk(pre.audio)
        return out_audio, metrics.total_gpu_ms + metrics.sola_ms

    @torch.inference_mode()
    def convert_offline(self, wav: np.ndarray, src_sr: int, out_sr: int = 48000) -> np.ndarray:
        """Convert a short preview clip (e.g. 3-8 s) in one clean GPU pass for instant auditioning."""
        if not self.synthesizer.is_loaded:
            raise RuntimeError("Chua nap model giong.")

        import soxr

        with self._param_lock:
            f0_method = self.f0_method
            pitch_shift = self.pitch_shift
            formant_shift = self.formant_shift
            index_rate = self.index_rate
            protect = self.protect
            f0_min = self.f0_min
            f0_max = self.f0_max

        x = np.ascontiguousarray(wav, dtype=np.float32).reshape(-1)
        wav_16k = soxr.resample(x, src_sr, 16000, quality="HQ").astype(np.float32, copy=False) if src_sr != 16000 else x

        # Pad to exact multiple of 320 samples (20 ms @ 16 kHz)
        rem = wav_16k.size % 320
        if rem != 0:
            wav_16k = np.pad(wav_16k, (0, 320 - rem))
        n_frames = wav_16k.size // 160
        wav_16k_t = torch.from_numpy(wav_16k)

        feats = self.content_encoder.extract(wav_16k_t, target_frames=n_frames)
        pitch, pitchf = self.pitch_manager.extract(
            wav_16k_t,
            target_frames=n_frames,
            method=f0_method,
            pitch_shift=pitch_shift,
            f0_min=f0_min,
            f0_max=f0_max,
        )
        feats = self.faiss_index.apply(feats, pitchf, index_rate=index_rate, protect=protect)

        effective_voc_sr = self.synthesizer.sample_rate
        if abs(formant_shift) > 1e-3:
            ratio = float(2.0 ** (formant_shift / 12.0))
            scaled_frames = max(4, int(round(n_frames * ratio)))
            feats = F.interpolate(
                feats.transpose(1, 2), size=scaled_frames, mode="linear", align_corners=False
            ).transpose(1, 2)
            pitchf_scaled = F.interpolate(pitchf.unsqueeze(1), size=scaled_frames, mode="nearest").squeeze(1)
            pitchf_scaled = torch.where(pitchf_scaled > 0.0, pitchf_scaled / ratio, pitchf_scaled)
            pitch, pitchf = quantize_f0_rvc(pitchf_scaled[0], f0_min=f0_min, f0_max=f0_max)
            effective_voc_sr = int(round(self.synthesizer.sample_rate * ratio))

        voc_audio = self.synthesizer.synthesize(feats, pitch, pitchf, sid=0)
        if effective_voc_sr != out_sr:
            voc_audio = soxr.resample(voc_audio, effective_voc_sr, out_sr, quality="HQ").astype(np.float32, copy=False)

        peak = float(np.max(np.abs(voc_audio))) if voc_audio.size > 0 else 0.0
        if peak > 0.95:
            voc_audio = voc_audio * (0.92 / peak)
        return np.ascontiguousarray(voc_audio, dtype=np.float32)
