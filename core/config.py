"""Configuration loader for RVC v2 Real-time Vietnamese Voice Changer."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class AudioConfig:
    preferred_host_apis: list[str] = field(default_factory=lambda: ["Windows WASAPI", "ASIO"])
    input_device: str | int | None = None
    output_device: str | int | None = None
    monitor_device: str | int | None = None
    enable_monitor: bool = False
    sample_rate: int = 48000
    channels: int = 1
    wasapi_exclusive: bool = False


@dataclass
class PreprocessConfig:
    denoise_backend: str = "rnnoise"
    vad_enabled: bool = True
    vad_threshold: float = 0.45
    rms_threshold_db: float = -48.0
    vad_hangover_ms: int = 200
    silence_fade_ms: int = 8


@dataclass
class WindowConfig:
    past_context_ms: int = 800
    block_size_ms: int = 128
    right_padding_ms: int = 30

    @property
    def total_window_ms(self) -> int:
        return self.past_context_ms + self.block_size_ms + self.right_padding_ms


@dataclass
class InferenceConfig:
    device: str = "cuda"
    precision: str = "fp16"
    backend: str = "pytorch"
    content_encoder_path: str = "assets/weights/contentvec-best"
    f0_method: str = "fcpe"
    f0_min: float = 50.0
    f0_max: float = 1100.0
    pitch_shift: float = 0.0
    formant_shift: float = 0.0
    model_path: str = ""
    index_path: str = ""
    index_rate: float = 0.15
    protect: float = 0.35


@dataclass
class SolaConfig:
    enabled: bool = True
    extra_ms: int = 38
    search_ms: int = 10


@dataclass
class AppConfig:
    active_preset: str = "gaming_vi"
    audio: AudioConfig = field(default_factory=AudioConfig)
    layer1_preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    layer2_window: WindowConfig = field(default_factory=WindowConfig)
    layer3_inference: InferenceConfig = field(default_factory=InferenceConfig)
    layer4_sola: SolaConfig = field(default_factory=SolaConfig)
    presets: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path = "configs/default_vi.yaml") -> AppConfig:
        config_path = Path(path)
        with config_path.open("r", encoding="utf-8") as f:
            raw: dict[str, Any] = yaml.safe_load(f) or {}

        return cls(
            active_preset=raw.get("active_preset", "gaming_vi"),
            audio=AudioConfig(**raw.get("audio", {})),
            layer1_preprocess=PreprocessConfig(**raw.get("layer1_preprocess", {})),
            layer2_window=WindowConfig(**raw.get("layer2_window", {})),
            layer3_inference=InferenceConfig(**raw.get("layer3_inference", {})),
            layer4_sola=SolaConfig(**raw.get("layer4_sola", {})),
            presets=raw.get("presets", {}),
        )
