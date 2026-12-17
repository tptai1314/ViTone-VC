"""Interactive Layer 1 Loopback Test: Mic (WASAPI) -> RNNoise -> Silero VAD -> Output (VB-Cable / Headphones).

Usage:
    python tests/test_loopback.py
    python tests/test_loopback.py --no-denoise
    python tests/test_loopback.py --no-vad
    python tests/test_loopback.py --block-ms 96 --duration 15
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.audio_io import WasapiAudioEngine
from core.config import AppConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Layer 1 WASAPI Loopback Test")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default_vi.yaml")
    parser.add_argument("--input", default=None, help="Input device index or name substring")
    parser.add_argument("--output", default=None, help="Output device index or name substring")
    parser.add_argument("--block-ms", type=int, default=None, help="Override block_size_ms (e.g. 96, 128)")
    parser.add_argument("--no-denoise", action="store_true", help="Disable RNNoise denoiser")
    parser.add_argument("--no-vad", action="store_true", help="Disable Silero VAD/RMS gate")
    parser.add_argument("--duration", type=float, default=0.0, help="Auto-stop after N seconds (0 = Ctrl+C)")
    args = parser.parse_args()

    cfg = AppConfig.from_yaml(args.config)
    if args.input is not None:
        cfg.audio.input_device = int(args.input) if args.input.isdigit() else args.input
    if args.output is not None:
        cfg.audio.output_device = int(args.output) if args.output.isdigit() else args.output
    if args.block_ms is not None:
        cfg.layer2_window.block_size_ms = args.block_ms
    if args.no_denoise:
        cfg.layer1_preprocess.denoise_backend = "none"
    if args.no_vad:
        cfg.layer1_preprocess.vad_enabled = False

    engine = WasapiAudioEngine(cfg, block_processor=None, prefer_virtual_output=True)
    try:
        stats = engine.start()
        print("=== LAYER 1 WASAPI LOOPBACK RUNNING ===")
        print(f"Input   : {stats.input_device} (HW lat: {stats.input_hw_latency_ms:.1f} ms)")
        print(f"Output  : {stats.output_device} (HW lat: {stats.output_hw_latency_ms:.1f} ms)")
        print(
            f"Settings: SR={stats.sample_rate}Hz | Block={cfg.layer2_window.block_size_ms}ms | "
            f"Denoise={cfg.layer1_preprocess.denoise_backend} | VAD={cfg.layer1_preprocess.vad_enabled}"
        )
        print("Hay deo tai nghe (tranh hu mic) va noi thu tieng Viet. Nhan Ctrl+C de dung.\n")

        t0 = time.perf_counter()
        while True:
            time.sleep(0.25)
            s = engine.get_stats()
            gate = "SPEECH " if s.is_speech else "SILENCE"
            print(
                f"\r[{gate}] RMS:{s.rms_db:6.1f}dB | VAD:{s.vad_prob:.2f} | "
                f"Denoise:{s.denoise_ms:4.2f}ms | VAD_t:{s.vad_ms:4.2f}ms | "
                f"E2E~{s.estimated_e2e_ms:5.1f}ms | Skip:{s.skipped_gpu_blocks}/{s.blocks_processed} | "
                f"UR:{s.out_underruns} OR:{s.in_overruns}",
                end="",
                flush=True,
            )
            if args.duration > 0 and (time.perf_counter() - t0) >= args.duration:
                break
    except KeyboardInterrupt:
        pass
    finally:
        print("\nStopping engine...")
        engine.close()


if __name__ == "__main__":
    main()
