"""app/main.py — Entry point cho ứng dụng desktop ViMask-RT."""

from __future__ import annotations

import argparse
from pathlib import Path

from core.config import AppConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ViMask-RT — Real-time Vietnamese Voice Anonymizer")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default_vi.yaml"),
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available WASAPI/ASIO audio devices and exit.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = AppConfig.from_yaml(args.config)

    if args.list_devices:
        from app.devices import list_low_latency_devices

        devices = list_low_latency_devices(cfg.audio.preferred_host_apis)
        print(f"Found {len(devices)} low-latency audio devices (WASAPI/ASIO):")
        for dev in devices:
            tag = "[VIRTUAL]" if dev.is_virtual else "         "
            print(
                f"  [{dev.index:2d}] {tag} {dev.host_api:14s} | "
                f"in:{dev.max_input_channels} out:{dev.max_output_channels} | "
                f"{int(dev.default_samplerate)}Hz | {dev.name}"
            )
        return

    print(
        f"ViMask-RT loaded '{args.config}' (preset={cfg.active_preset}, "
        f"block={cfg.layer2_window.block_size_ms}ms, f0={cfg.layer3_inference.f0_method})."
    )
    print("Run `python tests/check_env.py` to verify hardware & audio setup.")


if __name__ == "__main__":
    main()
