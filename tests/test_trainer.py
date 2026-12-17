"""End-to-end Voice Cloning smoke test on RTX 3050 4GB: Audio -> Train (f0G40k/f0D40k) -> Export .pth/.index -> Real-time Inference."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import AppConfig
from core.rvc_engine import RVCEngine
from core.trainer import TrainConfig, train_rvc_voice


def test_end_to_end_clone_and_realtime_reload() -> None:
    sr = 40000
    duration_sec = 6.0
    t = np.arange(int(sr * duration_sec), dtype=np.float64) / sr
    # Harmonic speech-like tone glide (180-260 Hz)
    f0 = 220.0 + 40.0 * np.sin(2.0 * np.pi * 1.2 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / sr
    wav = (0.4 * np.sin(phase) + 0.25 * np.sin(2.0 * phase) + 0.15 * np.sin(3.0 * phase)).astype(np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        sample_wav = tmp_dir / "sample_voice.wav"
        sf.write(str(sample_wav), wav, sr)

        out_models = tmp_dir / "models"
        logs: list[str] = []

        tcfg = TrainConfig(
            voice_name="smoke_test_vi",
            audio_paths=[sample_wav],
            sample_rate=40000,
            epochs=3,
            batch_size=2,
            use_denoise=False,
            output_dir=out_models,
        )

        res = train_rvc_voice(tcfg, on_progress=lambda st, pct, msg: logs.append(f"[{st}:{pct*100:5.1f}%] {msg}"))
        for line in logs[-6:]:
            print(" ", line)

        assert res.pth_path.exists() and res.pth_path.stat().st_size > 10_000_000
        assert res.index_path.exists() and res.index_path.stat().st_size > 1000
        print(
            f"[PASS] Trained & exported {res.pth_path.name} ({res.pth_path.stat().st_size / 1e6:.1f} MB) "
            f"& {res.index_path.name} in {res.elapsed_sec:.1f}s | Peak VRAM={res.peak_vram_mb:.0f} MB"
        )
        assert res.peak_vram_mb < 3800.0, f"Peak VRAM too close to 4GB limit: {res.peak_vram_mb:.0f} MB"

        # Now load the freshly trained .pth + .index directly into real-time RVCEngine!
        app_cfg = AppConfig.from_yaml(ROOT / "configs" / "default_vi.yaml")
        engine = RVCEngine(app_cfg, init_dummy_if_no_model=False)
        loaded_sr = engine.load_voice_model(res.pth_path, res.index_path, use_onnx=False)
        assert loaded_sr == 40000
        assert engine.is_ready and engine.faiss_index.is_loaded

        b = engine.window.block_samples_io
        out_audio, m = engine.infer_chunk(np.zeros(b, dtype=np.float32))
        assert out_audio.shape == (b,) and np.all(np.isfinite(out_audio))
        print(
            f"[PASS] Reloaded freshly cloned model into Real-time RVCEngine: "
            f"GPU={m.total_gpu_ms:.1f}ms, FAISS={m.faiss_ms:.1f}ms, VRAM={m.vram_reserved_mb:.0f}MB"
        )

    # Clean up temporary train cache folder
    cache_dir = ROOT / "assets" / "train_cache" / "smoke_test_vi"
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)


def test_gui_two_tabs_smoke() -> None:
    from app.ui import ViToneApp

    app = ViToneApp()
    app.update()
    app.tabs.set("Clone / Học Giọng Mới")
    app.update()
    app.tabs.set("Đổi giọng Real-time")
    app.update()
    app._on_close()
    cfg_user = ROOT / "configs" / "user_settings.json"
    if cfg_user.exists():
        cfg_user.unlink()
    print("[PASS] ViToneApp 2-tab GUI smoke test")


if __name__ == "__main__":
    test_end_to_end_clone_and_realtime_reload()
    test_gui_two_tabs_smoke()
    print("\nALL VOICE CLONING + REALTIME RELOAD TESTS PASSED!")
