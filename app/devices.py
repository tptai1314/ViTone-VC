"""app/devices.py — Quét & lọc thiết bị âm thanh độ trễ thấp (Windows WASAPI / ASIO) và Mic ảo (VB-Cable / VoiceMeeter)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import sounddevice as sd

VIRTUAL_CABLE_KEYWORDS = ("vb-audio", "cable", "voicemeeter", "virtual audio")


@dataclass(frozen=True)
class AudioDeviceInfo:
    index: int
    name: str
    host_api: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float
    default_low_input_latency_ms: float
    default_low_output_latency_ms: float
    is_virtual: bool


def list_low_latency_devices(
    preferred_host_apis: Iterable[str] = ("Windows WASAPI", "ASIO"),
) -> list[AudioDeviceInfo]:
    """Return input/output devices belonging to low-latency host APIs (WASAPI/ASIO)."""
    preferred = {api.lower() for api in preferred_host_apis}
    host_apis = sd.query_hostapis()
    devices = sd.query_devices()

    results: list[AudioDeviceInfo] = []
    for idx, dev in enumerate(devices):
        api_name = host_apis[dev["hostapi"]]["name"]
        if api_name.lower() not in preferred:
            continue
        name = dev["name"]
        lower_name = name.lower()
        is_virtual = any(kw in lower_name for kw in VIRTUAL_CABLE_KEYWORDS)
        results.append(
            AudioDeviceInfo(
                index=idx,
                name=name,
                host_api=api_name,
                max_input_channels=int(dev["max_input_channels"]),
                max_output_channels=int(dev["max_output_channels"]),
                default_samplerate=float(dev["default_samplerate"]),
                default_low_input_latency_ms=float(dev["default_low_input_latency"]) * 1000.0,
                default_low_output_latency_ms=float(dev["default_low_output_latency"]) * 1000.0,
                is_virtual=is_virtual,
            )
        )
    return results


def find_virtual_mic_outputs(
    preferred_host_apis: Iterable[str] = ("Windows WASAPI", "ASIO"),
) -> list[AudioDeviceInfo]:
    """Find virtual audio cable playback endpoints (e.g. 'CABLE Input') for routing to Discord/Zalo/Game."""
    devices = list_low_latency_devices(preferred_host_apis)
    return [d for d in devices if d.is_virtual and d.max_output_channels > 0]
