"""Layer 3.1: ContentVec 768-dim Feature Extractor (PyTorch FP16 & ONNX Runtime CUDA FP16)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import HubertModel


def _ensure_safetensors(model_dir: Path) -> None:
    """Convert legacy pytorch_model.bin -> model.safetensors once for fast, safe loading."""
    sf = model_dir / "model.safetensors"
    pt = model_dir / "pytorch_model.bin"
    if not sf.exists() and pt.exists():
        sd = torch.load(pt, map_location="cpu", weights_only=False)
        save_file({k: v.contiguous() for k, v in sd.items() if isinstance(v, torch.Tensor)}, str(sf))


class _ContentVecExportWrapper(torch.nn.Module):
    def __init__(self, hubert: HubertModel) -> None:
        super().__init__()
        self.hubert = hubert

    def forward(self, wav_16k: torch.Tensor) -> torch.Tensor:
        out = self.hubert(wav_16k)
        return out.last_hidden_state


class ContentVecEncoder:
    """RVC v2 ContentVec 768-dim encoder running on GPU in FP16 (PyTorch or ONNX Runtime)."""

    def __init__(
        self,
        model_dir: str | Path = "assets/weights/contentvec-best",
        device: str = "cuda",
        use_fp16: bool = True,
        onnx_path: str | Path | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.use_fp16 = bool(use_fp16 and self.device.type == "cuda")
        self.dtype = torch.float16 if self.use_fp16 else torch.float32

        self._ort_session: ort.InferenceSession | None = None
        self._model: HubertModel | None = None

        if onnx_path is not None and Path(onnx_path).exists():
            self._load_onnx(Path(onnx_path))
        else:
            self._load_pytorch()

    @property
    def backend(self) -> str:
        return "onnx" if self._ort_session is not None else "pytorch"

    def _load_pytorch(self) -> None:
        _ensure_safetensors(self.model_dir)
        model = HubertModel.from_pretrained(str(self.model_dir), use_safetensors=True)
        model.eval()
        model.to(device=self.device, dtype=self.dtype)
        for p in model.parameters():
            p.requires_grad_(False)
        self._model = model

    def _load_onnx(self, onnx_path: Path) -> None:
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if self.device.type == "cuda"
            else ["CPUExecutionProvider"]
        )
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._ort_session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)

    def export_onnx(self, out_path: str | Path, sample_len: int = 15360) -> Path:
        """Export ContentVec 768-dim encoder to ONNX (dynamic time axis) for ONNX Runtime CUDA."""
        if self._model is None:
            self._load_pytorch()
        assert self._model is not None

        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        wrapper = _ContentVecExportWrapper(self._model).eval()
        dummy = torch.zeros(1, sample_len, device=self.device, dtype=self.dtype)

        with torch.inference_mode():
            torch.onnx.export(
                wrapper,
                (dummy,),
                str(out),
                input_names=["wav_16k"],
                output_names=["feats"],
                dynamic_axes={"wav_16k": {1: "samples"}, "feats": {1: "frames"}},
                opset_version=17,
                do_constant_folding=True,
            )
        return out

    @torch.inference_mode()
    def extract(self, wav_16k: np.ndarray | torch.Tensor, target_frames: int) -> torch.Tensor:
        """Extract 768-dim ContentVec features upsampled 2x to exact `target_frames` (10 ms hop).

        Args:
            wav_16k: 1D or [1, T] float32 waveform at 16 kHz.
            target_frames: Exact F0/vocoder frame count (len(wav_16k) // 160).
        Returns:
            Tensor of shape [1, target_frames, 768] on `self.device` with `self.dtype`.
        """
        if isinstance(wav_16k, np.ndarray):
            wav_t = torch.from_numpy(np.ascontiguousarray(wav_16k, dtype=np.float32))
        else:
            wav_t = wav_16k
        if wav_t.ndim == 1:
            wav_t = wav_t.unsqueeze(0)

        if self._ort_session is not None:
            in_dtype = np.float16 if self.use_fp16 else np.float32
            inp = wav_t.detach().cpu().numpy().astype(in_dtype, copy=False)
            (feats_np,) = self._ort_session.run(["feats"], {"wav_16k": inp})
            feats = torch.from_numpy(feats_np).to(device=self.device, dtype=self.dtype)
        else:
            assert self._model is not None
            wav_t = wav_t.to(device=self.device, dtype=self.dtype)
            feats = self._model(wav_t).last_hidden_state

        # Guard FP16 numerical stability (e.g. near-zero silent frames)
        feats = torch.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

        # RVC v2 upsamples 20ms ContentVec features 2x -> 10ms F0/vocoder rate
        # Using exact target_frames alignment avoids +/- 1 frame mismatch from conv padding
        feats_t = feats.transpose(1, 2)  # [1, 768, T_cv]
        feats_up = F.interpolate(feats_t, size=target_frames, mode="nearest").transpose(1, 2)
        return feats_up.contiguous()
