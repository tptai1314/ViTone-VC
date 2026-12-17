"""Layer 3.2: Vietnamese-Optimized Pitch Extractors (FCPE & RMVPE) + Pitch Quantization.

- FCPE: Ultra-fast (~5-10 ms on laptop GPU), recommended default while gaming.
- RMVPE: Highest accuracy on Vietnamese creaky/glottalized tones (dau hoi, dau nga)
  and hoarse voices (~15-25 ms on laptop GPU).
- Hot-switching between FCPE and RMVPE is supported without restarting audio streams.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchfcpe

F0Method = Literal["fcpe", "rmvpe"]

# =============================================================================
# Self-contained RMVPE (E2E U-Net + BiGRU) matching official RVC `rmvpe.pt`
# =============================================================================


class _ConvBlockRes(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, momentum: float = 0.01) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
        )
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, (1, 1))
            self.is_shortcut = True
        else:
            self.is_shortcut = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_shortcut:
            return self.conv(x) + self.shortcut(x)
        return self.conv(x) + x


class _ResEncoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int] | None,
        n_blocks: int = 1,
        momentum: float = 0.01,
    ) -> None:
        super().__init__()
        self.n_blocks = n_blocks
        self.conv = nn.ModuleList()
        self.conv.append(_ConvBlockRes(in_channels, out_channels, momentum))
        for _ in range(n_blocks - 1):
            self.conv.append(_ConvBlockRes(out_channels, out_channels, momentum))
        self.kernel_size = kernel_size
        if kernel_size is not None:
            self.pool = nn.AvgPool2d(kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        for block in self.conv:
            x = block(x)
        if self.kernel_size is not None:
            return x, self.pool(x)
        return x


class _Encoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        in_size: int,
        n_encoders: int,
        kernel_size: tuple[int, int],
        n_blocks: int,
        out_channels: int = 16,
        momentum: float = 0.01,
    ) -> None:
        super().__init__()
        self.bn = nn.BatchNorm2d(in_channels, momentum=momentum)
        self.layers = nn.ModuleList()
        self.latent_channels = []
        for _ in range(n_encoders):
            self.layers.append(_ResEncoderBlock(in_channels, out_channels, kernel_size, n_blocks, momentum))
            self.latent_channels.append([out_channels, in_size])
            in_channels = out_channels
            out_channels *= 2
            in_size //= 2
        self.out_size = in_size
        self.out_channel = out_channels

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        concat_tensors: list[torch.Tensor] = []
        x = self.bn(x)
        for layer in self.layers:
            t, x = layer(x)
            concat_tensors.append(t)
        return x, concat_tensors


class _Intermediate(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, n_inters: int, n_blocks: int, momentum: float = 0.01) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(_ResEncoderBlock(in_channels, out_channels, None, n_blocks, momentum))
        for _ in range(n_inters - 1):
            self.layers.append(_ResEncoderBlock(out_channels, out_channels, None, n_blocks, momentum))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class _ResDecoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: tuple[int, int],
        n_blocks: int = 1,
        momentum: float = 0.01,
    ) -> None:
        super().__init__()
        out_padding = (0, 1) if stride == (1, 2) else (1, 1)
        self.conv1 = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=(3, 3),
                stride=stride,
                padding=(1, 1),
                output_padding=out_padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels, momentum=momentum),
            nn.ReLU(),
        )
        self.conv2 = nn.ModuleList()
        self.conv2.append(_ConvBlockRes(out_channels * 2, out_channels, momentum))
        for _ in range(n_blocks - 1):
            self.conv2.append(_ConvBlockRes(out_channels, out_channels, momentum))

    def forward(self, x: torch.Tensor, concat_tensor: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = torch.cat((x, concat_tensor), dim=1)
        for block in self.conv2:
            x = block(x)
        return x


class _Decoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        n_decoders: int,
        stride: tuple[int, int],
        n_blocks: int,
        momentum: float = 0.01,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(n_decoders):
            out_channels = in_channels // 2
            self.layers.append(_ResDecoderBlock(in_channels, out_channels, stride, n_blocks, momentum))
            in_channels = out_channels

    def forward(self, x: torch.Tensor, concat_tensors: list[torch.Tensor]) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x, concat_tensors[-1 - i])
        return x


class _DeepUnet(nn.Module):
    def __init__(
        self,
        kernel_size: tuple[int, int],
        n_blocks: int,
        en_de_layers: int = 5,
        inter_layers: int = 4,
        in_channels: int = 1,
        en_out_channels: int = 16,
    ) -> None:
        super().__init__()
        self.encoder = _Encoder(in_channels, 128, en_de_layers, kernel_size, n_blocks, en_out_channels)
        self.intermediate = _Intermediate(
            self.encoder.out_channel // 2, self.encoder.out_channel, inter_layers, n_blocks
        )
        self.decoder = _Decoder(self.encoder.out_channel, en_de_layers, kernel_size, n_blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, concat_tensors = self.encoder(x)
        x = self.intermediate(x)
        x = self.decoder(x, concat_tensors)
        return x


class _BiGRU(nn.Module):
    def __init__(self, input_features: int, hidden_features: int, num_layers: int) -> None:
        super().__init__()
        self.gru = nn.GRU(input_features, hidden_features, num_layers=num_layers, batch_first=True, bidirectional=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gru(x)[0]


class _RMVPEE2E(nn.Module):
    def __init__(
        self,
        n_blocks: int = 4,
        n_gru: int = 1,
        kernel_size: tuple[int, int] = (2, 2),
        en_de_layers: int = 5,
        inter_layers: int = 4,
        in_channels: int = 1,
        en_out_channels: int = 16,
    ) -> None:
        super().__init__()
        self.unet = _DeepUnet(kernel_size, n_blocks, en_de_layers, inter_layers, in_channels, en_out_channels)
        self.cnn = nn.Conv2d(en_out_channels, 3, (3, 3), padding=(1, 1))
        if n_gru:
            self.fc = nn.Sequential(
                _BiGRU(3 * 128, 256, n_gru),
                nn.Linear(512, 360),
                nn.Dropout(0.25),
                nn.Sigmoid(),
            )
        else:
            self.fc = nn.Sequential(nn.Linear(3 * 128, 360), nn.Dropout(0.25), nn.Sigmoid())

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        mel = mel.transpose(-1, -2).unsqueeze(1)
        x = self.cnn(self.unet(mel)).transpose(1, 2).flatten(-2)
        return self.fc(x)


class RMVPEExtractor:
    """Official RMVPE pitch extractor running on GPU in FP16 (~15-25 ms)."""

    def __init__(
        self,
        model_path: str | Path = "assets/weights/rmvpe.pt",
        device: str = "cuda",
        use_fp16: bool = True,
    ) -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.use_fp16 = bool(use_fp16 and self.device.type == "cuda")
        self.dtype = torch.float16 if self.use_fp16 else torch.float32

        self.model = _RMVPEE2E(n_blocks=4, n_gru=1, kernel_size=(2, 2))
        ckpt = torch.load(str(model_path), map_location="cpu", weights_only=False)
        self.model.load_state_dict(ckpt, strict=True)
        self.model.eval().to(device=self.device, dtype=self.dtype)
        for p in self.model.parameters():
            p.requires_grad_(False)

        # Precompute Mel filterbank (128 mels, 16 kHz, 30-8000 Hz, htk=True, norm=None — exact RMVPE spec)
        mel_basis = librosa.filters.mel(sr=16000, n_fft=1024, n_mels=128, fmin=30, fmax=8000, htk=True)
        self._mel_basis = torch.from_numpy(mel_basis).to(device=self.device, dtype=torch.float32)
        self._hann_win = torch.hann_window(1024, device=self.device, dtype=torch.float32)
        self._cents_mapping = torch.linspace(0.0, 7180.0, 360, device=self.device, dtype=torch.float32) + 1997.3794084376191

    @torch.inference_mode()
    def _mel_spectrogram(self, wav_16k: torch.Tensor) -> torch.Tensor:
        # wav_16k: [1, T] float32 on self.device
        fft = torch.stft(
            wav_16k,
            n_fft=1024,
            hop_length=160,
            win_length=1024,
            window=self._hann_win,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        mag = torch.abs(fft)
        mel = torch.matmul(self._mel_basis, mag)
        return torch.log(torch.clamp(mel, min=1e-5))

    @torch.inference_mode()
    def infer(
        self,
        wav_16k: torch.Tensor,
        target_frames: int,
        threshold: float = 0.03,
        f0_min: float = 50.0,
        f0_max: float = 1100.0,
    ) -> torch.Tensor:
        """Return continuous F0 tensor [target_frames] (float32 on self.device)."""
        wav_f32 = wav_16k.to(device=self.device, dtype=torch.float32)
        if wav_f32.ndim == 1:
            wav_f32 = wav_f32.unsqueeze(0)

        mel = self._mel_spectrogram(wav_f32)  # [1, 128, T_frames]
        n_frames = mel.shape[-1]
        n_pad = 32 * ((n_frames - 1) // 32 + 1) - n_frames
        if n_pad > 0:
            mel = F.pad(mel, (0, n_pad), mode="constant")

        hidden = self.model(mel.to(self.dtype))[:, :n_frames, :].float()  # [1, T, 360]
        salience = hidden[0]  # [T, 360]

        # Local weighted average around peak bin (+/- 4 bins)
        center = torch.argmax(salience, dim=-1)  # [T]
        sal_pad = F.pad(salience, (4, 4))        # [T, 368]
        cents_pad = F.pad(self._cents_mapping, (4, 4))
        offsets = torch.arange(9, device=self.device)  # [9]
        idx = center.unsqueeze(-1) + offsets.unsqueeze(0)  # [T, 9]

        weights = torch.gather(sal_pad, 1, idx)
        cents_win = cents_pad[idx]
        weighted_cents = (weights * cents_win).sum(dim=-1) / (weights.sum(dim=-1) + 1e-8)

        max_sal = salience.max(dim=-1).values
        f0 = 10.0 * (2.0 ** (weighted_cents / 1200.0))
        f0 = torch.where((max_sal >= threshold) & (f0 >= f0_min) & (f0 <= f0_max), f0, torch.zeros_like(f0))

        # Align exact length to `target_frames`
        if f0.numel() != target_frames:
            f0 = F.interpolate(f0.view(1, 1, -1), size=target_frames, mode="nearest").view(-1)
        return f0


class FCPEExtractor:
    """Bundled TorchFCPE pitch extractor (~5-10 ms on GPU, ideal for gaming)."""

    def __init__(self, device: str = "cuda") -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = torchfcpe.spawn_bundled_infer_model(device=str(self.device))

    @torch.inference_mode()
    def infer(
        self,
        wav_16k: torch.Tensor,
        target_frames: int,
        threshold: float = 0.006,
        f0_min: float = 50.0,
        f0_max: float = 1100.0,
    ) -> torch.Tensor:
        """Return continuous F0 tensor [target_frames] (float32 on self.device)."""
        wav = wav_16k.to(device=self.device, dtype=torch.float32)
        if wav.ndim == 1:
            wav = wav.unsqueeze(0).unsqueeze(-1)  # [1, T, 1]
        elif wav.ndim == 2:
            wav = wav.unsqueeze(-1)               # [1, T, 1]

        f0 = self.model.infer(
            wav,
            sr=16000,
            decoder_mode="local_argmax",
            threshold=threshold,
            f0_min=f0_min,
            f0_max=f0_max,
            interp_uv=False,
            output_interp_target_length=target_frames,
        )
        f0 = f0.squeeze().to(device=self.device, dtype=torch.float32)
        if f0.ndim == 0:
            f0 = f0.view(1)
        if f0.numel() != target_frames:
            f0 = F.interpolate(f0.view(1, 1, -1), size=target_frames, mode="nearest").view(-1)
        return torch.nan_to_num(f0, nan=0.0, posinf=0.0, neginf=0.0)


def quantize_f0_rvc(f0: torch.Tensor, f0_min: float = 50.0, f0_max: float = 1100.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert continuous F0 [T] -> RVC v2 (coarse_pitch [1, T] int64, pitchf [1, T] float32)."""
    f0_mel_min = 1127.0 * np.log(1.0 + f0_min / 700.0)
    f0_mel_max = 1127.0 * np.log(1.0 + f0_max / 700.0)

    f0_mel = 1127.0 * torch.log(1.0 + f0 / 700.0)
    voiced = f0 > 0.0
    scaled = (f0_mel - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0
    coarse = torch.where(voiced, torch.clamp(torch.round(scaled), 1.0, 255.0), torch.zeros_like(f0))
    return coarse.long().unsqueeze(0), f0.float().unsqueeze(0)


class PitchExtractorManager:
    """Lazy-loading manager allowing hot-switch between FCPE (gaming) and RMVPE (high-accuracy tones)."""

    def __init__(
        self,
        rmvpe_path: str | Path = "assets/weights/rmvpe.pt",
        device: str = "cuda",
        use_fp16: bool = True,
        default_method: F0Method = "fcpe",
    ) -> None:
        self.rmvpe_path = Path(rmvpe_path)
        self.device = device
        self.use_fp16 = use_fp16
        self._fcpe: FCPEExtractor | None = None
        self._rmvpe: RMVPEExtractor | None = None
        # Preload default extractor immediately
        self._get(default_method)

    def _get(self, method: F0Method) -> FCPEExtractor | RMVPEExtractor:
        m = method.lower()
        if m == "fcpe":
            if self._fcpe is None:
                self._fcpe = FCPEExtractor(device=self.device)
            return self._fcpe
        if m == "rmvpe":
            if self._rmvpe is None:
                self._rmvpe = RMVPEExtractor(model_path=self.rmvpe_path, device=self.device, use_fp16=self.use_fp16)
            return self._rmvpe
        raise ValueError(f"Unsupported f0_method '{method}'. Use 'fcpe' or 'rmvpe' for Vietnamese real-time.")

    @torch.inference_mode()
    def extract(
        self,
        wav_16k: np.ndarray | torch.Tensor,
        target_frames: int,
        method: F0Method = "fcpe",
        pitch_shift: float = 0.0,
        f0_min: float = 50.0,
        f0_max: float = 1100.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract F0, apply semitone pitch shift, and return (coarse_pitch [1, T], pitchf [1, T])."""
        if isinstance(wav_16k, np.ndarray):
            wav_t = torch.from_numpy(np.ascontiguousarray(wav_16k, dtype=np.float32))
        else:
            wav_t = wav_16k

        extractor = self._get(method)
        f0 = extractor.infer(wav_t, target_frames=target_frames, f0_min=f0_min, f0_max=f0_max)

        if pitch_shift != 0.0:
            factor = float(2.0 ** (pitch_shift / 12.0))
            f0 = torch.where(f0 > 0.0, f0 * factor, f0)

        return quantize_f0_rvc(f0, f0_min=f0_min, f0_max=f0_max)
