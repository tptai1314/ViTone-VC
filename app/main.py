"""app/main.py — Entry point cho ứng dụng desktop ViTone-VC (RVC v2 Real-time Tiếng Việt)."""

from __future__ import annotations

import argparse
from pathlib import Path

from core.config import AppConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ViTone-VC — Real-time Vietnamese RVC v2 Voice Changer")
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

    from app.ui import launch_gui

    launch_gui(config_path=args.config)


if __name__ == "__main__":
    main()
