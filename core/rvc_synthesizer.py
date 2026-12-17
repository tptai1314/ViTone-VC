"""Layer 3.4: Authentic RVC v2 Synthesizer (SynthesizerTrnMs768NSFsid — NSF-HiFiGAN 40k/48k) + ONNX FP16.

Weight parameter names match official RVC v2 `.pth` checkpoints (40 kHz and 48 kHz, f0=1)
so any model trained with RVC WebUI / Mangio / Applio loads directly without conversion.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import remove_weight_norm, weight_norm

LRELU_SLOPE = 0.1


def _get_padding(kernel_size: int, dilation: int = 1) -> int:
    return int((kernel_size * dilation - dilation) / 2)


def _sequence_mask(length: torch.Tensor, max_length: int | None = None) -> torch.Tensor:
    if max_length is None:
        max_length = int(length.max().item())
    x = torch.arange(max_length, dtype=length.dtype, device=length.device)
    return x.unsqueeze(0) < length.unsqueeze(1)


@torch.jit.script
def _fused_add_tanh_sigmoid_multiply(
    input_a: torch.Tensor,
    input_b: torch.Tensor,
    n_channels: torch.Tensor,
) -> torch.Tensor:
    n_ch = int(n_channels[0].item())
    in_act = input_a + input_b
    t_act = torch.tanh(in_act[:, :n_ch, :])
    s_act = torch.sigmoid(in_act[:, n_ch:, :])
    return t_act * s_act


class LayerNorm(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, -1)
        x = F.layer_norm(x, (self.channels,), self.gamma, self.beta, self.eps)
        return x.transpose(1, -1)


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        channels: int,
        out_channels: int,
        n_heads: int,
        p_dropout: float = 0.0,
        window_size: int | None = None,
    ) -> None:
        super().__init__()
        assert channels % n_heads == 0
        self.channels = channels
        self.out_channels = out_channels
        self.n_heads = n_heads
        self.k_channels = channels // n_heads
        self.window_size = window_size

        self.conv_q = nn.Conv1d(channels, channels, 1)
        self.conv_k = nn.Conv1d(channels, channels, 1)
        self.conv_v = nn.Conv1d(channels, channels, 1)
        self.conv_o = nn.Conv1d(channels, out_channels, 1)
        self.drop = nn.Dropout(p_dropout)

        if window_size is not None:
            rel_stddev = self.k_channels**-0.5
            self.emb_rel_k = nn.Parameter(torch.randn(1, window_size * 2 + 1, self.k_channels) * rel_stddev)
            self.emb_rel_v = nn.Parameter(torch.randn(1, window_size * 2 + 1, self.k_channels) * rel_stddev)

    def _get_relative_embeddings(self, relative_embeddings: torch.Tensor, length: int) -> torch.Tensor:
        assert self.window_size is not None
        pad_length = max(length - (self.window_size + 1), 0)
        slice_start = max((self.window_size + 1) - length, 0)
        slice_end = slice_start + 2 * length - 1
        if pad_length > 0:
            padded = F.pad(relative_embeddings, (0, 0, pad_length, pad_length, 0, 0))
        else:
            padded = relative_embeddings
        return padded[:, slice_start:slice_end]

    @staticmethod
    def _relative_position_to_absolute_position(x: torch.Tensor) -> torch.Tensor:
        b, h, length, _ = x.size()
        x = F.pad(x, (0, 1, 0, 0, 0, 0, 0, 0))
        x_flat = x.reshape(b, h, length * 2 * length)
        x_flat = F.pad(x_flat, (0, length - 1, 0, 0, 0, 0))
        return x_flat.reshape(b, h, length + 1, 2 * length - 1)[:, :, :length, length - 1 :]

    @staticmethod
    def _absolute_position_to_relative_position(x: torch.Tensor) -> torch.Tensor:
        b, h, length, _ = x.size()
        x = F.pad(x, (0, length - 1, 0, 0, 0, 0, 0, 0))
        x_flat = x.reshape(b, h, length * length + length * (length - 1))
        x_flat = F.pad(x_flat, (length, 0, 0, 0, 0, 0))
        return x_flat.reshape(b, h, length, 2 * length)[:, :, :, 1:]

    def forward(self, x: torch.Tensor, c: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        q = self.conv_q(x)
        k = self.conv_k(c)
        v = self.conv_v(c)

        b, d, t_s = k.size()
        t_t = q.size(2)
        query = q.reshape(b, self.n_heads, self.k_channels, t_t).transpose(2, 3)
        key = k.reshape(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)
        value = v.reshape(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)

        scores = torch.matmul(query / math.sqrt(self.k_channels), key.transpose(-2, -1))
        if self.window_size is not None:
            key_rel = self._get_relative_embeddings(self.emb_rel_k, t_s)
            rel_logits = torch.matmul(query / math.sqrt(self.k_channels), key_rel.unsqueeze(0).transpose(-2, -1))
            scores = scores + self._relative_position_to_absolute_position(rel_logits)

        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask == 0, -1e4)

        p_attn = self.drop(F.softmax(scores, dim=-1))
        output = torch.matmul(p_attn, value)
        if self.window_size is not None:
            rel_weights = self._absolute_position_to_relative_position(p_attn)
            val_rel = self._get_relative_embeddings(self.emb_rel_v, t_s)
            output = output + torch.matmul(rel_weights, val_rel.unsqueeze(0))

        output = output.transpose(2, 3).contiguous().reshape(b, d, t_t)
        return self.conv_o(output)


class FFN(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, filter_channels: int, kernel_size: int, p_dropout: float = 0.0) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.conv_1 = nn.Conv1d(in_channels, filter_channels, kernel_size)
        self.conv_2 = nn.Conv1d(filter_channels, out_channels, kernel_size)
        self.drop = nn.Dropout(p_dropout)

    def _same_pad(self, x: torch.Tensor) -> torch.Tensor:
        if self.kernel_size == 1:
            return x
        pad_l = (self.kernel_size - 1) // 2
        pad_r = self.kernel_size // 2
        return F.pad(x, (pad_l, pad_r))

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        x = self.conv_1(self._same_pad(x * x_mask))
        x = torch.relu(x)
        x = self.drop(x)
        x = self.conv_2(self._same_pad(x * x_mask))
        return x * x_mask


class Encoder(nn.Module):
    def __init__(
        self,
        hidden_channels: int,
        filter_channels: int,
        n_heads: int,
        n_layers: int,
        kernel_size: int = 1,
        p_dropout: float = 0.0,
        window_size: int = 10,
    ) -> None:
        super().__init__()
        self.n_layers = n_layers
        self.drop = nn.Dropout(p_dropout)
        self.attn_layers = nn.ModuleList()
        self.norm_layers_1 = nn.ModuleList()
        self.ffn_layers = nn.ModuleList()
        self.norm_layers_2 = nn.ModuleList()
        for _ in range(n_layers):
            self.attn_layers.append(
                MultiHeadAttention(hidden_channels, hidden_channels, n_heads, p_dropout=p_dropout, window_size=window_size)
            )
            self.norm_layers_1.append(LayerNorm(hidden_channels))
            self.ffn_layers.append(FFN(hidden_channels, hidden_channels, filter_channels, kernel_size, p_dropout=p_dropout))
            self.norm_layers_2.append(LayerNorm(hidden_channels))

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        attn_mask = x_mask.unsqueeze(2) * x_mask.unsqueeze(-1)
        x = x * x_mask
        for i in range(self.n_layers):
            y = self.attn_layers[i](x, x, attn_mask)
            y = self.drop(y)
            x = self.norm_layers_1[i](x + y)
            y = self.ffn_layers[i](x, x_mask)
            y = self.drop(y)
            x = self.norm_layers_2[i](x + y)
        return x * x_mask


class TextEncoder768(nn.Module):
    def __init__(
        self,
        out_channels: int,
        hidden_channels: int,
        filter_channels: int,
        n_heads: int,
        n_layers: int,
        kernel_size: int,
        p_dropout: float,
        f0: bool = True,
    ) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels
        self.emb_phone = nn.Linear(768, hidden_channels)
        self.lrelu = nn.LeakyReLU(LRELU_SLOPE, inplace=True)
        self.emb_pitch = nn.Embedding(256, hidden_channels) if f0 else None
        self.encoder = Encoder(hidden_channels, filter_channels, n_heads, n_layers, kernel_size, p_dropout)
        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

    def forward(
        self,
        phone: torch.Tensor,
        pitch: torch.Tensor | None,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if pitch is not None and self.emb_pitch is not None:
            x = self.emb_phone(phone) + self.emb_pitch(pitch)
        else:
            x = self.emb_phone(phone)
        x = x * math.sqrt(self.hidden_channels)
        x = self.lrelu(x)
        x = x.transpose(1, -1)  # [B, H, T]
        x_mask = _sequence_mask(lengths, x.size(2)).unsqueeze(1).to(x.dtype)
        x = self.encoder(x * x_mask, x_mask)
        stats = self.proj(x) * x_mask
        m, logs = torch.split(stats, self.out_channels, dim=1)
        return m, logs, x_mask


class WN(nn.Module):
    def __init__(
        self,
        hidden_channels: int,
        kernel_size: int,
        dilation_rate: int,
        n_layers: int,
        gin_channels: int = 0,
        p_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_channels = hidden_channels
        self.n_layers = n_layers
        self.gin_channels = gin_channels
        self.in_layers = nn.ModuleList()
        self.res_skip_layers = nn.ModuleList()
        self.drop = nn.Dropout(p_dropout)

        if gin_channels != 0:
            self.cond_layer = weight_norm(nn.Conv1d(gin_channels, 2 * hidden_channels * n_layers, 1), name="weight")

        for i in range(n_layers):
            dilation = dilation_rate**i
            padding = int((kernel_size * dilation - dilation) / 2)
            self.in_layers.append(
                weight_norm(nn.Conv1d(hidden_channels, 2 * hidden_channels, kernel_size, dilation=dilation, padding=padding), name="weight")
            )
            res_skip_ch = hidden_channels if i == n_layers - 1 else 2 * hidden_channels
            self.res_skip_layers.append(weight_norm(nn.Conv1d(hidden_channels, res_skip_ch, 1), name="weight"))

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor, g: torch.Tensor | None = None) -> torch.Tensor:
        output = torch.zeros_like(x)
        n_ch_tensor = torch.IntTensor([self.hidden_channels])
        g_cond = self.cond_layer(g) if (g is not None and self.gin_channels != 0) else None

        for i in range(self.n_layers):
            x_in = self.in_layers[i](x)
            if g_cond is not None:
                cond_off = i * 2 * self.hidden_channels
                g_l = g_cond[:, cond_off : cond_off + 2 * self.hidden_channels, :]
            else:
                g_l = torch.zeros_like(x_in)
            acts = _fused_add_tanh_sigmoid_multiply(x_in, g_l, n_ch_tensor)
            acts = self.drop(acts)
            res_skip_acts = self.res_skip_layers[i](acts)
            if i < self.n_layers - 1:
                x = (x + res_skip_acts[:, : self.hidden_channels, :]) * x_mask
                output = output + res_skip_acts[:, self.hidden_channels :, :]
            else:
                output = output + res_skip_acts
        return output * x_mask

    def remove_weight_norm(self) -> None:
        if self.gin_channels != 0:
            remove_weight_norm(self.cond_layer)
        for layer in self.in_layers:
            remove_weight_norm(layer)
        for layer in self.res_skip_layers:
            remove_weight_norm(layer)


class Flip(nn.Module):
    def forward(self, x: torch.Tensor, *args: Any, reverse: bool = False, **kwargs: Any) -> torch.Tensor:
        return torch.flip(x, [1])


class ResidualCouplingLayer(nn.Module):
    def __init__(
        self,
        channels: int,
        hidden_channels: int,
        kernel_size: int,
        dilation_rate: int,
        n_layers: int,
        p_dropout: float = 0.0,
        gin_channels: int = 0,
    ) -> None:
        super().__init__()
        self.half_channels = channels // 2
        self.pre = nn.Conv1d(self.half_channels, hidden_channels, 1)
        self.enc = WN(hidden_channels, kernel_size, dilation_rate, n_layers, p_dropout=p_dropout, gin_channels=gin_channels)
        self.post = nn.Conv1d(hidden_channels, self.half_channels, 1)

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor, g: torch.Tensor | None = None, reverse: bool = True) -> torch.Tensor:
        x0, x1 = torch.split(x, [self.half_channels, self.half_channels], dim=1)
        h = self.pre(x0) * x_mask
        h = self.enc(h, x_mask, g=g)
        m = self.post(h) * x_mask
        x1 = (x1 - m) * x_mask if reverse else (x1 + m) * x_mask
        return torch.cat([x0, x1], dim=1)

    def remove_weight_norm(self) -> None:
        self.enc.remove_weight_norm()


class ResidualCouplingBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        hidden_channels: int,
        kernel_size: int,
        dilation_rate: int,
        n_layers: int,
        n_flows: int = 4,
        gin_channels: int = 0,
    ) -> None:
        super().__init__()
        self.flows = nn.ModuleList()
        for _ in range(n_flows):
            self.flows.append(
                ResidualCouplingLayer(channels, hidden_channels, kernel_size, dilation_rate, n_layers, gin_channels=gin_channels)
            )
            self.flows.append(Flip())

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor, g: torch.Tensor | None = None, reverse: bool = True) -> torch.Tensor:
        flows = reversed(self.flows) if reverse else self.flows
        for flow in flows:
            x = flow(x, x_mask, g=g, reverse=reverse)
        return x

    def remove_weight_norm(self) -> None:
        for i in range(0, len(self.flows), 2):
            self.flows[i].remove_weight_norm()


class SineGen(nn.Module):
    def __init__(
        self,
        samp_rate: int,
        harmonic_num: int = 0,
        sine_amp: float = 0.1,
        noise_std: float = 0.003,
        voiced_threshold: float = 0.0,
    ) -> None:
        super().__init__()
        self.sine_amp = sine_amp
        self.noise_std = noise_std
        self.harmonic_num = harmonic_num
        self.dim = harmonic_num + 1
        self.sampling_rate = samp_rate
        self.voiced_threshold = voiced_threshold

    def forward(self, f0: torch.Tensor, upp: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # f0: [B, T_frames, 1] -> float32 phase accumulation avoids FP16 quantization noise
        with torch.no_grad():
            f0_f32 = f0.float()
            harmonics = torch.arange(1, self.dim + 1, device=f0.device, dtype=torch.float32).view(1, 1, -1)
            fn = f0_f32 * harmonics  # [B, T_frames, dim]

            rad = (fn / self.sampling_rate) % 1.0
            rand_ini = torch.rand(fn.shape[0], 1, fn.shape[2], device=f0.device, dtype=torch.float32)
            rand_ini[:, :, 0] = 0.0

            rad_frames = F.interpolate(
                rad.transpose(1, 2), scale_factor=float(upp), mode="linear", align_corners=False
            ).transpose(1, 2)
            phase = (torch.cumsum(rad_frames, dim=1) + rand_ini) * (2.0 * math.pi)
            sine_waves = torch.sin(phase) * self.sine_amp

            uv = (f0_f32 > self.voiced_threshold).float()
            uv_up = F.interpolate(uv.transpose(1, 2), scale_factor=float(upp), mode="nearest").transpose(1, 2)
            noise_amp = uv_up * self.noise_std + (1.0 - uv_up) * self.sine_amp / 3.0
            noise = noise_amp * torch.randn_like(sine_waves)
            sine_waves = sine_waves * uv_up + noise
            return sine_waves.to(f0.dtype), uv_up.to(f0.dtype), noise.to(f0.dtype)


class SourceModuleHnNSF(nn.Module):
    def __init__(self, sampling_rate: int, harmonic_num: int = 0, sine_amp: float = 0.1, add_noise_std: float = 0.003) -> None:
        super().__init__()
        self.l_sin_gen = SineGen(sampling_rate, harmonic_num, sine_amp, add_noise_std)
        self.l_linear = nn.Linear(harmonic_num + 1, 1)
        self.l_tanh = nn.Tanh()

    def forward(self, x: torch.Tensor, upp: int) -> tuple[torch.Tensor, None, None]:
        sine_wavs, _, _ = self.l_sin_gen(x, upp)
        sine_merge = self.l_tanh(self.l_linear(sine_wavs))
        return sine_merge, None, None


class ResBlock1(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: tuple[int, ...] = (1, 3, 5)) -> None:
        super().__init__()
        self.convs1 = nn.ModuleList(
            [weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=d, padding=_get_padding(kernel_size, d))) for d in dilation]
        )
        self.convs2 = nn.ModuleList(
            [weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=1, padding=_get_padding(kernel_size, 1))) for _ in dilation]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, LRELU_SLOPE)
            xt = c1(xt)
            xt = F.leaky_relu(xt, LRELU_SLOPE)
            xt = c2(xt)
            x = xt + x
        return x

    def remove_weight_norm(self) -> None:
        for c in self.convs1:
            remove_weight_norm(c)
        for c in self.convs2:
            remove_weight_norm(c)


class ResBlock2(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: tuple[int, ...] = (1, 3)) -> None:
        super().__init__()
        self.convs = nn.ModuleList(
            [weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=d, padding=_get_padding(kernel_size, d))) for d in dilation]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c in self.convs:
            xt = F.leaky_relu(x, LRELU_SLOPE)
            xt = c(xt)
            x = xt + x
        return x

    def remove_weight_norm(self) -> None:
        for c in self.convs:
            remove_weight_norm(c)


class GeneratorNSF(nn.Module):
    def __init__(
        self,
        initial_channel: int,
        resblock: str,
        resblock_kernel_sizes: list[int],
        resblock_dilation_sizes: list[list[int]],
        upsample_rates: list[int],
        upsample_initial_channel: int,
        upsample_kernel_sizes: list[int],
        gin_channels: int,
        sr: int,
    ) -> None:
        super().__init__()
        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)
        self.upp = int(math.prod(upsample_rates))
        self.m_source = SourceModuleHnNSF(sampling_rate=sr, harmonic_num=0)

        self.noise_convs = nn.ModuleList()
        self.conv_pre = nn.Conv1d(initial_channel, upsample_initial_channel, 7, 1, padding=3)
        resblock_cls = ResBlock1 if str(resblock) == "1" else ResBlock2

        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            c_cur = upsample_initial_channel // (2 ** (i + 1))
            self.ups.append(
                weight_norm(
                    nn.ConvTranspose1d(
                        upsample_initial_channel // (2**i),
                        c_cur,
                        k,
                        u,
                        padding=(k - u) // 2,
                    )
                )
            )
            if i + 1 < len(upsample_rates):
                stride_f0 = int(math.prod(upsample_rates[i + 1 :]))
                self.noise_convs.append(
                    nn.Conv1d(1, c_cur, kernel_size=stride_f0 * 2, stride=stride_f0, padding=stride_f0 // 2)
                )
            else:
                self.noise_convs.append(nn.Conv1d(1, c_cur, kernel_size=1))

        self.resblocks = nn.ModuleList()
        ch = upsample_initial_channel
        for i in range(len(self.ups)):
            ch = upsample_initial_channel // (2 ** (i + 1))
            for k, d in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                self.resblocks.append(resblock_cls(ch, k, tuple(d)))

        self.conv_post = nn.Conv1d(ch, 1, 7, 1, padding=3, bias=False)
        self.cond = nn.Conv1d(gin_channels, upsample_initial_channel, 1) if gin_channels != 0 else None

    def forward(self, x: torch.Tensor, f0: torch.Tensor, g: torch.Tensor | None = None) -> torch.Tensor:
        har_source, _, _ = self.m_source(f0.unsqueeze(-1), self.upp)
        har_source = har_source.transpose(1, 2)  # [B, 1, T_audio]

        x = self.conv_pre(x)
        if g is not None and self.cond is not None:
            x = x + self.cond(g)

        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, LRELU_SLOPE)
            x = self.ups[i](x)
            x_source = self.noise_convs[i](har_source)
            x = x + x_source
            xs: torch.Tensor | None = None
            for j in range(self.num_kernels):
                rb = self.resblocks[i * self.num_kernels + j](x)
                xs = rb if xs is None else xs + rb
            assert xs is not None
            x = xs / self.num_kernels

        x = F.leaky_relu(x)
        x = self.conv_post(x)
        return torch.tanh(x)

    def remove_weight_norm(self) -> None:
        for up in self.ups:
            remove_weight_norm(up)
        for rb in self.resblocks:
            rb.remove_weight_norm()


class SynthesizerTrnMs768NSFsid(nn.Module):
    """Official RVC v2 inference synthesizer (768-dim ContentVec + F0 + NSF-HiFiGAN 40k/48k)."""

    def __init__(
        self,
        spec_channels: int,
        segment_size: int,
        inter_channels: int,
        hidden_channels: int,
        filter_channels: int,
        n_heads: int,
        n_layers: int,
        kernel_size: int,
        p_dropout: float,
        resblock: str,
        resblock_kernel_sizes: list[int],
        resblock_dilation_sizes: list[list[int]],
        upsample_rates: list[int],
        upsample_initial_channel: int,
        upsample_kernel_sizes: list[int],
        spk_embed_dim: int,
        gin_channels: int,
        sr: int,
    ) -> None:
        super().__init__()
        self.sr = int(sr)
        self.hop_size = int(math.prod(upsample_rates))
        self.enc_p = TextEncoder768(
            inter_channels, hidden_channels, filter_channels, n_heads, n_layers, kernel_size, p_dropout, f0=True
        )
        self.dec = GeneratorNSF(
            inter_channels,
            resblock,
            resblock_kernel_sizes,
            resblock_dilation_sizes,
            upsample_rates,
            upsample_initial_channel,
            upsample_kernel_sizes,
            gin_channels=gin_channels,
            sr=self.sr,
        )
        self.flow = ResidualCouplingBlock(inter_channels, hidden_channels, 5, 1, 3, gin_channels=gin_channels)
        self.emb_g = nn.Embedding(spk_embed_dim, gin_channels)

    def remove_weight_norm(self) -> None:
        self.dec.remove_weight_norm()
        self.flow.remove_weight_norm()

    def infer(
        self,
        phone: torch.Tensor,
        phone_lengths: torch.Tensor,
        pitch: torch.Tensor,
        nsff0: torch.Tensor,
        sid: torch.Tensor,
    ) -> torch.Tensor:
        g = self.emb_g(sid).unsqueeze(-1)
        m_p, logs_p, x_mask = self.enc_p(phone, pitch, phone_lengths)
        # Deterministic mean + small noise scale matching official RVC inference (0.66666)
        z_p = (m_p + torch.exp(logs_p) * torch.randn_like(m_p) * 0.66666) * x_mask
        z = self.flow(z_p, x_mask, g=g, reverse=True)
        o = self.dec(z * x_mask, nsff0, g=g)
        return o

    def forward(
        self,
        phone: torch.Tensor,
        phone_lengths: torch.Tensor,
        pitch: torch.Tensor,
        nsff0: torch.Tensor,
        sid: torch.Tensor,
    ) -> torch.Tensor:
        return self.infer(phone, phone_lengths, pitch, nsff0, sid)


def default_rvc_v2_config(sr: int = 40000, spk_embed_dim: int = 109) -> list[Any]:
    """Standard official RVC v2 18-element config for 40 kHz or 48 kHz models."""
    if sr == 48000:
        upsample_rates = [12, 10, 2, 2]
        upsample_kernels = [24, 20, 4, 4]
    elif sr == 40000:
        upsample_rates = [10, 10, 2, 2]
        upsample_kernels = [16, 16, 4, 4]
    else:
        raise ValueError(f"Unsupported RVC v2 sample rate: {sr} (expected 40000 or 48000).")
    return [
        1025,                       # spec_channels
        32,                         # segment_size
        192,                        # inter_channels
        192,                        # hidden_channels
        768,                        # filter_channels
        2,                          # n_heads
        6,                          # n_layers
        3,                          # kernel_size
        0,                          # p_dropout
        "1",                        # resblock
        [3, 7, 11],                 # resblock_kernel_sizes
        [[1, 3, 5], [1, 3, 5], [1, 3, 5]],  # resblock_dilation_sizes
        upsample_rates,
        512,                        # upsample_initial_channel
        upsample_kernels,
        spk_embed_dim,
        256,                        # gin_channels
        sr,
    ]


class RVCSynthesizerRunner:
    """Loads RVC v2 `.pth` (PyTorch FP16) or `.onnx` (ONNX Runtime CUDA FP16) and synthesizes audio."""

    def __init__(
        self,
        device: str = "cuda",
        use_fp16: bool = True,
    ) -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.use_fp16 = bool(use_fp16 and self.device.type == "cuda")
        self.dtype = torch.float16 if self.use_fp16 else torch.float32

        self.model: SynthesizerTrnMs768NSFsid | None = None
        self.ort_session: ort.InferenceSession | None = None
        self.sample_rate: int = 40000
        self.model_path: Path | None = None

    @property
    def is_loaded(self) -> bool:
        return self.model is not None or self.ort_session is not None

    @property
    def backend(self) -> str:
        return "onnx" if self.ort_session is not None else "pytorch"

    def load_pth(self, pth_path: str | Path) -> int:
        """Load standard RVC v2 `.pth` checkpoint and return its native sample rate (40000 or 48000)."""
        path = Path(pth_path)
        if not path.exists():
            raise FileNotFoundError(f"RVC model not found: {path}")

        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        version = ckpt.get("version", "v2")
        if version != "v2":
            raise ValueError(f"Only RVC v2 (768-dim) checkpoints are supported, got version='{version}'.")
        if not ckpt.get("f0", 1):
            raise ValueError("Model checkpoint has f0=0 (no pitch guidance), which cannot preserve Vietnamese tones.")

        cfg = list(ckpt["config"])
        weight = ckpt["weight"]
        # Dynamically sync speaker embedding size from actual checkpoint weight
        if "emb_g.weight" in weight:
            cfg[-3] = int(weight["emb_g.weight"].shape[0])

        sr_raw = ckpt.get("sr", cfg[-1])
        if isinstance(sr_raw, str):
            sr = 48000 if "48" in sr_raw else (40000 if "40" in sr_raw else int(sr_raw))
        else:
            sr = int(sr_raw)
        cfg[-1] = sr

        net = SynthesizerTrnMs768NSFsid(*cfg)
        net.load_state_dict(weight, strict=False)
        net.eval()
        net.remove_weight_norm()
        net.to(device=self.device, dtype=self.dtype)
        for p in net.parameters():
            p.requires_grad_(False)

        self.model = net
        self.ort_session = None
        self.sample_rate = sr
        self.model_path = path
        return sr

    def init_untrained(self, sr: int = 40000) -> int:
        """Initialize an architecture-identical RVC v2 synthesizer (useful for GPU latency/VRAM tests)."""
        cfg = default_rvc_v2_config(sr=sr)
        net = SynthesizerTrnMs768NSFsid(*cfg)
        net.eval()
        net.remove_weight_norm()
        net.to(device=self.device, dtype=self.dtype)
        for p in net.parameters():
            p.requires_grad_(False)
        self.model = net
        self.ort_session = None
        self.sample_rate = sr
        self.model_path = None
        return sr

    def export_onnx(self, out_path: str | Path, n_frames: int = 96) -> Path:
        """Export currently loaded RVC v2 synthesizer to ONNX (dynamic time axis) for ONNX Runtime CUDA."""
        if self.model is None:
            raise RuntimeError("Load a PyTorch RVC v2 model before exporting to ONNX.")
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        phone = torch.zeros(1, n_frames, 768, device=self.device, dtype=self.dtype)
        phone_lengths = torch.tensor([n_frames], device=self.device, dtype=torch.long)
        pitch = torch.zeros(1, n_frames, device=self.device, dtype=torch.long)
        nsff0 = torch.zeros(1, n_frames, device=self.device, dtype=self.dtype)
        sid = torch.tensor([0], device=self.device, dtype=torch.long)

        with torch.inference_mode():
            torch.onnx.export(
                self.model,
                (phone, phone_lengths, pitch, nsff0, sid),
                str(out),
                input_names=["phone", "phone_lengths", "pitch", "nsff0", "sid"],
                output_names=["audio"],
                dynamic_axes={
                    "phone": {1: "frames"},
                    "pitch": {1: "frames"},
                    "nsff0": {1: "frames"},
                    "audio": {2: "samples"},
                },
                opset_version=17,
                do_constant_folding=True,
            )
        return out

    def load_onnx(self, onnx_path: str | Path, sr: int = 40000) -> int:
        """Load exported ONNX synthesizer on CUDAExecutionProvider."""
        path = Path(onnx_path)
        if not path.exists():
            raise FileNotFoundError(f"ONNX synthesizer not found: {path}")
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if self.device.type == "cuda"
            else ["CPUExecutionProvider"]
        )
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.ort_session = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
        self.model = None
        self.sample_rate = int(sr)
        self.model_path = path
        return self.sample_rate

    @torch.inference_mode()
    def synthesize(
        self,
        feats: torch.Tensor,
        pitch: torch.Tensor,
        pitchf: torch.Tensor,
        sid: int = 0,
    ) -> np.ndarray:
        """Synthesize 1D float32 audio waveform at `self.sample_rate` (40 kHz or 48 kHz)."""
        n_frames = feats.shape[1]

        if self.ort_session is not None:
            np_dtype = np.float16 if self.use_fp16 else np.float32
            inputs = {
                "phone": feats.detach().cpu().numpy().astype(np_dtype, copy=False),
                "phone_lengths": np.array([n_frames], dtype=np.int64),
                "pitch": pitch.detach().cpu().numpy().astype(np.int64, copy=False),
                "nsff0": pitchf.detach().cpu().numpy().astype(np_dtype, copy=False),
                "sid": np.array([sid], dtype=np.int64),
            }
            (audio_np,) = self.ort_session.run(["audio"], inputs)
            return np.ascontiguousarray(audio_np.squeeze(), dtype=np.float32)

        if self.model is None:
            raise RuntimeError("No RVC v2 synthesizer loaded.")

        phone_lengths = torch.tensor([n_frames], device=self.device, dtype=torch.long)
        sid_t = torch.tensor([sid], device=self.device, dtype=torch.long)
        out = self.model.infer(
            feats.to(device=self.device, dtype=self.dtype),
            phone_lengths,
            pitch.to(device=self.device, dtype=torch.long),
            pitchf.to(device=self.device, dtype=self.dtype),
            sid_t,
        )
        audio = out.squeeze().float().detach().cpu().numpy()
        return np.ascontiguousarray(np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)
