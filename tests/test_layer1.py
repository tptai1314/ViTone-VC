"""Automated unit & benchmark tests for Layer 1: RingBuffer, RNNoise, Silero VAD+Hangover, WASAPI Stream."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.audio_io import LockFreeRingBuffer, WasapiAudioEngine
from core.config import AppConfig, PreprocessConfig
from core.preprocess import Layer1Preprocessor, RNNoiseDenoiser, compute_rms_db


def test_ring_buffer_wraparound_and_limits() -> None:
    rb = LockFreeRingBuffer(capacity=100)
    # Write/read across wrap-around multiple times
    for step in range(25):
        data = np.arange(step * 37, step * 37 + 37, dtype=np.float32)
        written = rb.write(data)
        assert written == 37
        out = np.empty(37, dtype=np.float32)
        ok = rb.read_into(out)
        assert ok and np.array_equal(out, data)

    # Underrun fills zeros safely
    out = np.ones(16, dtype=np.float32)
    assert rb.read_into(out) is False
    assert np.all(out == 0.0)
    assert rb.underruns == 1

    # Overrun caps cleanly without raising
    big = np.ones(150, dtype=np.float32)
    assert rb.write(big) == 100
    assert rb.overruns == 1
    print("[PASS] LockFreeRingBuffer wrap-around, underrun, overrun")


def test_rnnoise_speed_and_noise_reduction() -> None:
    sr = 48000
    block = int(sr * 0.128)  # 6144 samples (128 ms)
    denoiser = RNNoiseDenoiser(sample_rate=sr)

    rng = np.random.default_rng(42)
    # Feed stationary white/fan-like noise and verify attenuation + < 5ms CPU time
    times_ms = []
    out_rms_list = []
    in_rms = -24.0
    noise_amp = 10.0 ** (in_rms / 20.0)

    for i in range(15):
        noise = (rng.standard_normal(block) * noise_amp).astype(np.float32)
        t0 = time.perf_counter()
        out, _prob = denoiser.process(noise)
        dt = (time.perf_counter() - t0) * 1000.0
        assert out.shape == noise.shape and out.dtype == np.float32
        assert np.all(np.isfinite(out))
        if i >= 3:  # steady-state after warm-up
            times_ms.append(dt)
            out_rms_list.append(compute_rms_db(out))

    mean_ms = float(np.mean(times_ms))
    per_10ms_frame = mean_ms / (block / 480.0)
    mean_out_rms = float(np.mean(out_rms_list))
    attenuation_db = in_rms - mean_out_rms
    denoiser.close()

    print(
        f"[PASS] RNNoiseDenoiser: {per_10ms_frame:.2f}ms per 10ms frame "
        f"({mean_ms:.2f}ms/128ms batch, RTF={mean_ms / 128.0:.3f}), "
        f"noise attenuation={attenuation_db:.1f} dB ({in_rms:.1f} -> {mean_out_rms:.1f} dBFS)"
    )
    assert per_10ms_frame < 2.0, f"RNNoise frame too slow: {per_10ms_frame:.2f}ms"
    assert attenuation_db > 6.0, f"RNNoise attenuation too low: {attenuation_db:.1f} dB"


def test_layer1_vad_silence_and_hangover() -> None:
    sr = 48000
    block = int(sr * 0.128)
    cfg = PreprocessConfig(
        denoise_backend="rnnoise",
        vad_enabled=True,
        vad_threshold=0.45,
        rms_threshold_db=-48.0,
        vad_hangover_ms=200,
        silence_fade_ms=8,
    )
    pre = Layer1Preprocessor(sample_rate=sr, cfg=cfg)

    # Pure silence -> must bypass GPU (is_speech=False) and output exact zeros
    silence = np.zeros(block, dtype=np.float32)
    times_total = []
    for i in range(6):
        res = pre.process(silence)
        assert res.is_speech is False
        assert np.all(res.audio == 0.0)
        if i >= 1:
            times_total.append(res.denoise_ms + res.vad_ms)

    # Simulate speech detected then sudden drop -> verify 200ms hangover keeps gate open
    pre.vad._hangover_samples = int(sr * 0.200)
    pre.vad._was_speech = True
    res_hang1 = pre.process(np.full(block, 0.01, dtype=np.float32))
    assert res_hang1.is_speech is True, "Hangover should keep gate open during first 128ms tail"

    res_hang2 = pre.process(np.full(block, 0.01, dtype=np.float32))
    assert res_hang2.is_speech is True, "Hangover (200ms) should still cover remaining 72ms tail"

    # Next silent block -> gate closes with smooth fade-out (non-zero head, zero tail)
    res_close = pre.process(np.full(block, 0.05, dtype=np.float32))
    assert res_close.is_speech is False
    assert np.all(res_close.audio[1000:] == 0.0), "After fade-out, silent block must be pure zeros"

    # Subsequent silent block -> pure zeros
    res_zero = pre.process(silence)
    assert res_zero.is_speech is False
    assert np.all(res_zero.audio == 0.0)

    pre.close()
    print(f"[PASS] Layer1Preprocessor VAD + 200ms Vietnamese hangover + fade-out (mean={np.mean(times_total):.2f}ms/block)")


def test_wasapi_engine_short_smoke() -> None:
    cfg = AppConfig.from_yaml(ROOT / "configs" / "default_vi.yaml")
    # Force pure silence output during automated smoke test to avoid speaker feedback!
    cfg.layer1_preprocess.vad_enabled = True
    cfg.layer1_preprocess.rms_threshold_db = 0.0  # Gate stays closed -> zero output to speakers

    engine = WasapiAudioEngine(cfg, block_processor=None, prefer_virtual_output=False)
    try:
        start_stats = engine.start()
        time.sleep(1.0)
        stats = engine.get_stats()
    finally:
        engine.close()

    print(
        f"[PASS] WasapiAudioEngine 1s smoke test: "
        f"in='{start_stats.input_device}' ({start_stats.input_hw_latency_ms:.1f}ms), "
        f"out='{start_stats.output_device}' ({start_stats.output_hw_latency_ms:.1f}ms), "
        f"blocks={stats.blocks_processed}, worker={stats.total_worker_ms:.2f}ms, "
        f"overruns={stats.in_overruns}, underruns={stats.out_underruns}"
    )
    assert stats.blocks_processed >= 5, f"Expected >= 5 blocks in 1s, got {stats.blocks_processed}"
    assert stats.total_worker_ms < 10.0, f"Layer 1 worker too slow: {stats.total_worker_ms:.2f}ms"


if __name__ == "__main__":
    test_ring_buffer_wraparound_and_limits()
    test_rnnoise_speed_and_noise_reduction()
    test_layer1_vad_silence_and_hangover()
    test_wasapi_engine_short_smoke()
    print("\nALL LAYER 1 TESTS PASSED!")
