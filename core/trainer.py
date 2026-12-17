"""Training Step 3 & 4: Authentic RVC v2 Fine-Tuning (FP16 AMP, 4 GB VRAM Safe) & FAISS Index Builder.

Fine-tunes from official `pretrained_v2/f0G{40k|48k}.pth` and `f0D{40k|48k}.pth`,
exports a clean stripped inference checkpoint `assets/models/<voice_name>.pth`
(100% compatible with both ViTone-VC and official RVC WebUI/Applio), and builds
`assets/models/<voice_name>.index` automatically.
"""

from __future__ import annotations

import gc
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import faiss
import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from torch.nn.utils import weight_norm
from torch.utils.data import DataLoader, Dataset

from core.rvc_synthesizer import (
    LRELU_SLOPE,
    WN,
    SynthesizerTrnMs768NSFsid,
    _sequence_mask,
    default_rvc_v2_config,
)
from core.trainer_preprocess import PreparedDataset, prepare_training_dataset

ProgressCallback = Callable[[str, float, str], None]


@dataclass
class TrainConfig:
    voice_name: str
    audio_paths: list[str | Path]
    sample_rate: int = 40000          # 40000 (fastest & lowest VRAM on 4 GB) or 48000
    epochs: int = 80                  # 60-150 for clean 2-10 min voice fine-tune
    batch_size: int = 2               # 2 fits comfortably in ~2 GB on RTX 3050 4 GB
    learning_rate: float = 1e-4
    use_denoise: bool = True
    device: str = "cuda"
    output_dir: Path = Path("assets/models")


@dataclass
class TrainResult:
    pth_path: Path
    index_path: Path
    sample_rate: int
    epochs_completed: int
    final_mel_loss: float
    elapsed_sec: float
    peak_vram_mb: float


# =============================================================================
# Training-only modules matching official RVC v2 `f0G*.pth` & `f0D*.pth` (strict=True)
# =============================================================================


class PosteriorEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: int,
        kernel_size: int = 5,
        dilation_rate: int = 1,
        n_layers: int = 16,
        gin_channels: int = 256,
    ) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.pre = nn.Conv1d(in_channels, hidden_channels, 1)
        self.enc = WN(hidden_channels, kernel_size, dilation_rate, n_layers, gin_channels=gin_channels)
        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

    def forward(
        self,
        x: torch.Tensor,
        x_lengths: torch.Tensor,
        g: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x_mask = _sequence_mask(x_lengths, x.size(2)).unsqueeze(1).to(x.dtype)
        x = self.pre(x) * x_mask
        x = self.enc(x, x_mask, g=g)
        stats = self.proj(x) * x_mask
        m, logs = torch.split(stats, self.out_channels, dim=1)
        z = (m + torch.randn_like(m) * torch.exp(logs)) * x_mask
        return z, m, logs, x_mask


def _rand_slice_segments(
    x: torch.Tensor,
    x_lengths: torch.Tensor,
    segment_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    b, d, _ = x.size()
    ids_str_max = torch.clamp(x_lengths - segment_size + 1, min=1)
    ids_str = (torch.rand(b, device=x.device) * ids_str_max.float()).to(dtype=torch.long)
    ret = torch.zeros(b, d, segment_size, dtype=x.dtype, device=x.device)
    for i in range(b):
        s = int(ids_str[i].item())
        ret[i] = x[i, :, s : s + segment_size]
    return ret, ids_str


def _slice_segments_1d(x: torch.Tensor, ids_str: torch.Tensor, segment_size: int) -> torch.Tensor:
    b = x.size(0)
    ret = torch.zeros(b, segment_size, dtype=x.dtype, device=x.device)
    for i in range(b):
        s = int(ids_str[i].item())
        ret[i] = x[i, s : s + segment_size]
    return ret


def _slice_segments_2d(x: torch.Tensor, ids_str: torch.Tensor, segment_size: int) -> torch.Tensor:
    b, c, _ = x.size()
    ret = torch.zeros(b, c, segment_size, dtype=x.dtype, device=x.device)
    for i in range(b):
        s = int(ids_str[i].item())
        ret[i] = x[i, :, s : s + segment_size]
    return ret


class SynthesizerTrnMs768NSFsidTrain(SynthesizerTrnMs768NSFsid):
    """Training wrapper adding PosteriorEncoder (`enc_q`) with 100% key match to `f0G*.pth`."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        spec_channels = args[0]
        self.segment_size = int(args[1])
        inter_channels = args[2]
        hidden_channels = args[3]
        gin_channels = args[16]
        self.enc_q = PosteriorEncoder(
            spec_channels,
            inter_channels,
            hidden_channels,
            kernel_size=5,
            dilation_rate=1,
            n_layers=16,
            gin_channels=gin_channels,
        )

    def forward(
        self,
        phone: torch.Tensor,
        phone_lengths: torch.Tensor,
        pitch: torch.Tensor,
        pitchf: torch.Tensor,
        y: torch.Tensor,
        y_lengths: torch.Tensor,
        ds: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
        g = self.emb_g(ds).unsqueeze(-1)
        m_p, logs_p, x_mask = self.enc_p(phone, pitch, phone_lengths)
        z, m_q, logs_q, y_mask = self.enc_q(y, y_lengths, g=g)
        z_p = self.flow(z, y_mask, g=g, reverse=False)

        z_slice, ids_slice = _rand_slice_segments(z, y_lengths, self.segment_size)
        pitchf_slice = _slice_segments_1d(pitchf, ids_slice, self.segment_size)
        o = self.dec(z_slice, pitchf_slice, g=g)
        return o, ids_slice, x_mask, y_mask, (z, z_p, m_p, logs_p, m_q, logs_q)


class DiscriminatorS(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv1d(1, 16, 15, 1, padding=7)),
                weight_norm(nn.Conv1d(16, 64, 41, 4, groups=4, padding=20)),
                weight_norm(nn.Conv1d(64, 256, 41, 4, groups=16, padding=20)),
                weight_norm(nn.Conv1d(256, 1024, 41, 4, groups=64, padding=20)),
                weight_norm(nn.Conv1d(1024, 1024, 41, 4, groups=256, padding=20)),
                weight_norm(nn.Conv1d(1024, 1024, 5, 1, padding=2)),
            ]
        )
        self.conv_post = weight_norm(nn.Conv1d(1024, 1, 3, 1, padding=1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        fmap: list[torch.Tensor] = []
        for conv in self.convs:
            x = conv(x)
            x = F.leaky_relu(x, LRELU_SLOPE)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return torch.flatten(x, 1, -1), fmap


class DiscriminatorP(nn.Module):
    def __init__(self, period: int, kernel_size: int = 5, stride: int = 3) -> None:
        super().__init__()
        self.period = period
        pad = (kernel_size - 1) // 2
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(1, 32, (kernel_size, 1), (stride, 1), padding=(pad, 0))),
                weight_norm(nn.Conv2d(32, 128, (kernel_size, 1), (stride, 1), padding=(pad, 0))),
                weight_norm(nn.Conv2d(128, 512, (kernel_size, 1), (stride, 1), padding=(pad, 0))),
                weight_norm(nn.Conv2d(512, 1024, (kernel_size, 1), (stride, 1), padding=(pad, 0))),
                weight_norm(nn.Conv2d(1024, 1024, (kernel_size, 1), 1, padding=(pad, 0))),
            ]
        )
        self.conv_post = weight_norm(nn.Conv2d(1024, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        fmap: list[torch.Tensor] = []
        b, c, t = x.shape
        if t % self.period != 0:
            n_pad = self.period - (t % self.period)
            x = F.pad(x, (0, n_pad), "reflect")
            t = t + n_pad
        x = x.view(b, c, t // self.period, self.period)
        for conv in self.convs:
            x = conv(x)
            x = F.leaky_relu(x, LRELU_SLOPE)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return torch.flatten(x, 1, -1), fmap


class MultiPeriodDiscriminatorV2(nn.Module):
    """Exact RVC v2 9-branch discriminator matching official `f0D40k.pth` & `f0D48k.pth`."""

    def __init__(self) -> None:
        super().__init__()
        periods = [2, 3, 5, 7, 11, 17, 23, 37]
        self.discriminators = nn.ModuleList([DiscriminatorS()] + [DiscriminatorP(p) for p in periods])

    def forward(
        self,
        y: torch.Tensor,
        y_hat: torch.Tensor,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[list[torch.Tensor]], list[list[torch.Tensor]]]:
        y_d_rs, y_d_gs, fmap_rs, fmap_gs = [], [], [], []
        for disc in self.discriminators:
            y_d_r, fmap_r = disc(y)
            y_d_g, fmap_g = disc(y_hat)
            y_d_rs.append(y_d_r)
            y_d_gs.append(y_d_g)
            fmap_rs.append(fmap_r)
            fmap_gs.append(fmap_g)
        return y_d_rs, y_d_gs, fmap_rs, fmap_gs


# =============================================================================
# Losses & Dataset
# =============================================================================


class MelLossHelper:
    """Computes official 80-band log-mel spectrograms from linear specs and waveforms."""

    def __init__(self, sample_rate: int, hop_size: int, device: torch.device) -> None:
        self.hop_size = hop_size
        self.n_fft = 2048
        mel_basis = librosa.filters.mel(sr=sample_rate, n_fft=self.n_fft, n_mels=80, fmin=0.0, fmax=None)
        self.mel_basis = torch.from_numpy(mel_basis).to(device=device, dtype=torch.float32)
        self.hann_win = torch.hann_window(self.n_fft, device=device, dtype=torch.float32)

    def spec_to_mel(self, spec: torch.Tensor) -> torch.Tensor:
        mel = torch.matmul(self.mel_basis, spec.float())
        return torch.log(torch.clamp(mel, min=1e-5))

    def wav_to_mel(self, wav: torch.Tensor) -> torch.Tensor:
        # wav: [B, 1, T]
        pad = (self.n_fft - self.hop_size) // 2
        y = F.pad(wav.float(), (pad, pad), mode="reflect").squeeze(1)
        stft = torch.stft(
            y,
            n_fft=self.n_fft,
            hop_length=self.hop_size,
            win_length=self.n_fft,
            window=self.hann_win,
            center=False,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        mag = torch.sqrt(stft.real.pow(2) + stft.imag.pow(2) + 1e-6)
        mel = torch.matmul(self.mel_basis, mag)
        return torch.log(torch.clamp(mel, min=1e-5))


def _feature_loss(fmap_r: list[list[torch.Tensor]], fmap_g: list[list[torch.Tensor]]) -> torch.Tensor:
    loss = torch.zeros((), device=fmap_g[0][0].device, dtype=torch.float32)
    for dr, dg in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr, dg):
            loss = loss + torch.mean(torch.abs(rl.float().detach() - gl.float()))
    return loss * 2.0


def _discriminator_loss(
    disc_real_outputs: list[torch.Tensor],
    disc_generated_outputs: list[torch.Tensor],
) -> torch.Tensor:
    loss = torch.zeros((), device=disc_real_outputs[0].device, dtype=torch.float32)
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
        r_loss = torch.mean((1.0 - dr.float()) ** 2)
        g_loss = torch.mean(dg.float() ** 2)
        loss = loss + (r_loss + g_loss)
    return loss


def _generator_loss(disc_outputs: list[torch.Tensor]) -> torch.Tensor:
    loss = torch.zeros((), device=disc_outputs[0].device, dtype=torch.float32)
    for dg in disc_outputs:
        loss = loss + torch.mean((1.0 - dg.float()) ** 2)
    return loss


def _kl_loss(
    z_p: torch.Tensor,
    logs_q: torch.Tensor,
    m_p: torch.Tensor,
    logs_p: torch.Tensor,
    z_mask: torch.Tensor,
) -> torch.Tensor:
    z_p = z_p.float()
    logs_q = logs_q.float()
    m_p = m_p.float()
    logs_p = logs_p.float()
    z_mask = z_mask.float()
    kl = logs_p - logs_q - 0.5 + 0.5 * ((z_p - m_p) ** 2) * torch.exp(-2.0 * logs_p)
    return torch.sum(kl * z_mask) / torch.clamp(torch.sum(z_mask), min=1.0)


class _ClipDataset(Dataset):
    def __init__(self, clip_files: list[Path]) -> None:
        self.items = [torch.load(str(p), map_location="cpu", weights_only=False) for p in clip_files]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.items[idx]


def _collate_clips(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    b = len(batch)
    max_frames = max(item["spec"].shape[1] for item in batch)
    max_wav = max(item["wav"].shape[0] for item in batch)

    spec_padded = torch.zeros(b, 1025, max_frames, dtype=torch.float32)
    phone_padded = torch.zeros(b, max_frames, 768, dtype=torch.float32)
    pitch_padded = torch.zeros(b, max_frames, dtype=torch.long)
    pitchf_padded = torch.zeros(b, max_frames, dtype=torch.float32)
    wav_padded = torch.zeros(b, 1, max_wav, dtype=torch.float32)
    lengths = torch.zeros(b, dtype=torch.long)

    for i, item in enumerate(batch):
        t = item["spec"].shape[1]
        w = item["wav"].shape[0]
        spec_padded[i, :, :t] = item["spec"]
        phone_padded[i, :t, :] = item["phone"]
        pitch_padded[i, :t] = item["pitch"]
        pitchf_padded[i, :t] = item["pitchf"]
        wav_padded[i, 0, :w] = item["wav"]
        lengths[i] = t

    return {
        "spec": spec_padded,
        "phone": phone_padded,
        "pitch": pitch_padded,
        "pitchf": pitchf_padded,
        "wav": wav_padded,
        "lengths": lengths,
    }


# =============================================================================
# Pretrained Downloader, Export & FAISS Builder
# =============================================================================


def ensure_pretrained_v2(sample_rate: int = 40000, weights_dir: str | Path = "assets/weights") -> tuple[Path, Path]:
    """Ensure official `pretrained_v2/f0G{sr}.pth` and `f0D{sr}.pth` exist locally."""
    tag = "48k" if sample_rate == 48000 else "40k"
    root = Path(weights_dir)
    g_rel = f"pretrained_v2/f0G{tag}.pth"
    d_rel = f"pretrained_v2/f0D{tag}.pth"
    g_path = root / g_rel
    d_path = root / d_rel

    if not g_path.exists():
        hf_hub_download("lj1995/VoiceConversionWebUI", g_rel, local_dir=str(root))
    if not d_path.exists():
        hf_hub_download("lj1995/VoiceConversionWebUI", d_rel, local_dir=str(root))
    return g_path, d_path


def export_inference_pth(
    net_g: SynthesizerTrnMs768NSFsidTrain,
    model_cfg: list[Any],
    out_path: str | Path,
    sample_rate: int,
    epoch: int,
) -> Path:
    """Save official RVC v2 stripped FP16 inference `.pth` (compatible with ViTone-VC & RVC WebUI)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    state_dict = {
        k: v.detach().cpu().half()
        for k, v in net_g.state_dict().items()
        if not k.startswith("enc_q.")
    }
    sr_tag = "48k" if sample_rate == 48000 else "40k"
    ckpt = {
        "weight": state_dict,
        "config": model_cfg,
        "info": f"ViTone-VC fine-tuned ({epoch} epochs, {sr_tag})",
        "sr": sr_tag,
        "f0": 1,
        "version": "v2",
    }
    torch.save(ckpt, str(out))
    return out


def build_faiss_index(clip_files: list[Path], out_path: str | Path) -> Path:
    """Build an RVC v2 `.index` file from all extracted ContentVec 768-dim features."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    feats_list = [torch.load(str(p), map_location="cpu", weights_only=False)["phone"].numpy() for p in clip_files]
    big_npy = np.ascontiguousarray(np.concatenate(feats_list, axis=0), dtype=np.float32)

    # Shuffle for balanced k-means clustering
    rng = np.random.default_rng(42)
    big_npy = big_npy[rng.permutation(big_npy.shape[0])]
    n_vecs = big_npy.shape[0]

    if n_vecs >= 4096:
        n_ivf = min(int(16 * np.sqrt(n_vecs)), max(16, n_vecs // 39))
        index = faiss.index_factory(768, f"IVF{n_ivf},Flat")
        index_ivf = faiss.extract_index_ivf(index)
        index_ivf.nprobe = 1
        index.train(big_npy)
        index.add(big_npy)
    else:
        # Small/short voice recording -> exact FlatL2 index (fast & lossless)
        index = faiss.IndexFlatL2(768)
        index.add(big_npy)

    faiss.write_index(index, str(out))
    return out


# =============================================================================
# Main 1-Click Voice Cloning Entrypoint
# =============================================================================


def train_rvc_voice(
    cfg: TrainConfig,
    on_progress: ProgressCallback | None = None,
    stop_event: threading.Event | None = None,
) -> TrainResult:
    """End-to-end 1-click Vietnamese RVC v2 voice cloning pipeline (4 GB VRAM safe)."""
    t_start = time.perf_counter()

    def _emit(stage: str, pct: float, msg: str) -> None:
        if on_progress is not None:
            on_progress(stage, pct, msg)

    def _check_stop() -> None:
        if stop_event is not None and stop_event.is_set():
            raise InterruptedError("Nguoi dung da dung qua trinh hoc giong.")

    # Sanitize voice name for filenames
    safe_name = "".join(c if (c.isalnum() or c in ("_", "-")) else "_" for c in cfg.voice_name.strip())
    if not safe_name:
        safe_name = "my_voice"

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    # Steps 1 & 2: Preprocess + Feature Extraction
    prepared: PreparedDataset = prepare_training_dataset(
        audio_paths=cfg.audio_paths,
        voice_name=safe_name,
        sample_rate=cfg.sample_rate,
        use_denoise=cfg.use_denoise,
        device=str(device),
        on_progress=on_progress,
        stop_event=stop_event,
    )

    _check_stop()
    _emit("pretrained", 0.36, f"Kiem tra/tai pretrained RVC v2 ({cfg.sample_rate // 1000}k)...")
    g_pre_path, d_pre_path = ensure_pretrained_v2(sample_rate=cfg.sample_rate)

    # Step 3: Initialize Generator + Discriminator from official pretrained_v2
    g_ckpt = torch.load(str(g_pre_path), map_location="cpu", weights_only=False)["model"]
    d_ckpt = torch.load(str(d_pre_path), map_location="cpu", weights_only=False)["model"]
    spk_dim = int(g_ckpt["emb_g.weight"].shape[0])

    model_cfg = default_rvc_v2_config(sr=cfg.sample_rate, spk_embed_dim=spk_dim)
    net_g = SynthesizerTrnMs768NSFsidTrain(*model_cfg).to(device)
    net_d = MultiPeriodDiscriminatorV2().to(device)
    net_g.load_state_dict(g_ckpt, strict=True)
    net_d.load_state_dict(d_ckpt, strict=True)
    del g_ckpt, d_ckpt

    optim_g = torch.optim.AdamW(net_g.parameters(), lr=cfg.learning_rate, betas=(0.8, 0.99), eps=1e-9)
    optim_d = torch.optim.AdamW(net_d.parameters(), lr=cfg.learning_rate, betas=(0.8, 0.99), eps=1e-9)
    sched_g = torch.optim.lr_scheduler.ExponentialLR(optim_g, gamma=0.999875)
    sched_d = torch.optim.lr_scheduler.ExponentialLR(optim_d, gamma=0.999875)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    mel_helper = MelLossHelper(cfg.sample_rate, prepared.hop_size, device=device)
    dataset = _ClipDataset(prepared.clip_files)
    effective_bs = min(max(1, cfg.batch_size), len(dataset))
    loader = DataLoader(dataset, batch_size=effective_bs, shuffle=True, collate_fn=_collate_clips, drop_last=False)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    net_g.train()
    net_d.train()

    final_mel_loss = 0.0
    epochs_done = 0
    _emit(
        "train",
        0.38,
        f"Bat dau fine-tune '{safe_name}' ({cfg.epochs} epochs, {len(dataset)} doan, batch={effective_bs})...",
    )

    try:
        for epoch in range(1, cfg.epochs + 1):
            _check_stop()
            t_ep = time.perf_counter()
            ep_mel = 0.0
            ep_gen = 0.0
            steps = 0

            for batch in loader:
                _check_stop()
                spec = batch["spec"].to(device, non_blocking=True)
                phone = batch["phone"].to(device, non_blocking=True)
                pitch = batch["pitch"].to(device, non_blocking=True)
                pitchf = batch["pitchf"].to(device, non_blocking=True)
                wav = batch["wav"].to(device, non_blocking=True)
                lengths = batch["lengths"].to(device, non_blocking=True)
                sid = torch.zeros(spec.size(0), dtype=torch.long, device=device)

                # --- Forward Generator ---
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                    y_hat, ids_slice, _x_mask, y_mask, (_z, z_p, m_p, logs_p, _m_q, logs_q) = net_g(
                        phone, lengths, pitch, pitchf, spec, lengths, sid
                    )
                    mel = mel_helper.spec_to_mel(spec)
                    y_mel = _slice_segments_2d(mel, ids_slice, net_g.segment_size)
                    y_hat_mel = mel_helper.wav_to_mel(y_hat)
                    y = _slice_segments_2d(wav, ids_slice * prepared.hop_size, net_g.segment_size * prepared.hop_size)

                    # --- Discriminator step ---
                    y_d_hat_r, y_d_hat_g, _, _ = net_d(y, y_hat.detach())
                    loss_disc = _discriminator_loss(y_d_hat_r, y_d_hat_g)

                optim_d.zero_grad(set_to_none=True)
                scaler.scale(loss_disc).backward()
                scaler.unscale_(optim_d)
                torch.nn.utils.clip_grad_norm_(net_d.parameters(), 1000.0)
                scaler.step(optim_d)

                # --- Generator step ---
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                    y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = net_d(y, y_hat)
                    loss_mel = F.l1_loss(y_mel.float(), y_hat_mel.float()) * 45.0
                    loss_kl = _kl_loss(z_p, logs_q, m_p, logs_p, y_mask)
                    loss_fm = _feature_loss(fmap_r, fmap_g)
                    loss_gen = _generator_loss(y_d_hat_g)
                    loss_gen_all = loss_gen + loss_fm + loss_mel + loss_kl

                optim_g.zero_grad(set_to_none=True)
                scaler.scale(loss_gen_all).backward()
                scaler.unscale_(optim_g)
                torch.nn.utils.clip_grad_norm_(net_g.parameters(), 1000.0)
                scale_before = scaler.get_scale()
                scaler.step(optim_g)
                scaler.update()
                step_accepted = scaler.get_scale() >= scale_before

                ep_mel += float(loss_mel.item())
                ep_gen += float(loss_gen.item())
                steps += 1

            if steps > 0 and step_accepted:
                sched_g.step()
                sched_d.step()
            epochs_done = epoch
            final_mel_loss = ep_mel / max(1, steps)
            mean_gen = ep_gen / max(1, steps)
            ep_sec = time.perf_counter() - t_ep
            eta_sec = ep_sec * (cfg.epochs - epoch)
            vram_mb = torch.cuda.max_memory_allocated() / (1024**2) if device.type == "cuda" else 0.0

            pct = 0.38 + 0.54 * (epoch / cfg.epochs)
            _emit(
                "train",
                pct,
                f"Epoch {epoch}/{cfg.epochs} | Mel: {final_mel_loss:.2f} | Gen: {mean_gen:.2f} | "
                f"{ep_sec:.1f}s/ep | Con ~{int(eta_sec)}s | Peak VRAM: {vram_mb:.0f} MB",
            )

        # Step 4: Export inference `.pth` + Build FAISS `.index`
        _emit("export", 0.94, f"Dang xuat model {safe_name}.pth ...")
        out_dir = Path(cfg.output_dir)
        pth_path = export_inference_pth(net_g, model_cfg, out_dir / f"{safe_name}.pth", cfg.sample_rate, epochs_done)

        _emit("index", 0.97, f"Dang tao chi muc FAISS {safe_name}.index ...")
        index_path = build_faiss_index(prepared.clip_files, out_dir / f"{safe_name}.index")

        peak_vram = torch.cuda.max_memory_allocated() / (1024**2) if device.type == "cuda" else 0.0
        elapsed = time.perf_counter() - t_start
        _emit(
            "done",
            1.0,
            f"HOAN TAT! Da luu {pth_path.name} & {index_path.name} trong {elapsed:.1f}s (Peak VRAM: {peak_vram:.0f} MB).",
        )
        return TrainResult(
            pth_path=pth_path,
            index_path=index_path,
            sample_rate=cfg.sample_rate,
            epochs_completed=epochs_done,
            final_mel_loss=final_mel_loss,
            elapsed_sec=elapsed,
            peak_vram_mb=peak_vram,
        )
    finally:
        del net_g, net_d, optim_g, optim_d
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
