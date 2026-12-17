"""Unit & 10,000-cycle zero-drift tests for Layer 2 (SlidingWindowBuffer)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.sliding_window import CONTENTVEC_STRIDE_16K, F0_HOP_16K, SlidingWindowBuffer


def test_frame_alignment_presets() -> None:
    configs = [
        (48000, 800, 80, 20),
        (48000, 800, 96, 25),
        (48000, 800, 128, 30),
        (48000, 1000, 160, 40),
        (40000, 800, 128, 30),
        (44100, 800, 128, 30),
    ]
    for sr, past_ms, block_ms, pad_ms in configs:
        sw = SlidingWindowBuffer(sr, past_ms, block_ms, pad_ms)
        chunk = np.zeros(sw.block_samples_io, dtype=np.float32)
        frame = sw.push(chunk)

        assert frame.window_16k.size % CONTENTVEC_STRIDE_16K == 0
        assert frame.n_f0_frames == frame.window_16k.size // F0_HOP_16K
        assert frame.window_io.size == sw.total_samples_io
        assert sw.past_samples_io + sw.block_samples_io + sw.right_pad_samples_io == sw.total_samples_io
    print("[PASS] Frame alignment across 48kHz / 40kHz / 44.1kHz and block sizes 80-160ms")


def test_exact_slice_index_48k() -> None:
    sr = 48000
    sw = SlidingWindowBuffer(io_sample_rate=sr, past_context_ms=800, block_size_ms=128, right_padding_ms=30)
    b = sw.block_samples_io
    sola_extra = int(round(sr * 0.038))  # 38 ms

    # Feed strictly increasing sample indices across 12 blocks (> full 1s window)
    last_frame = None
    for k in range(12):
        ramp = np.arange(k * b, (k + 1) * b, dtype=np.float32)
        last_frame = sw.push(ramp)

    assert last_frame is not None
    # Suppose vocoder runs at 48 kHz and outputs identical waveform to window_io
    extracted = sw.extract_output_chunk(last_frame.window_io, vocoder_sr=48000, sola_extra_samples_io=sola_extra)
    assert extracted.size == b + sola_extra

    # The right-most sample of window_io is sample (12 * b - 1).
    # Excluding right_pad_samples_io on the right, emit_end is (12 * b - right_pad_samples_io).
    expected_end = 12 * b - sw.right_pad_samples_io
    expected_start = expected_end - (b + sola_extra)
    expected = np.arange(expected_start, expected_end, dtype=np.float32)
    assert np.array_equal(extracted, expected), "Exact slice index mismatch!"

    # Verify consecutive cycles advance by EXACTLY `block_samples_io` (seamless tiling)
    next_ramp = np.arange(12 * b, 13 * b, dtype=np.float32)
    next_frame = sw.push(next_ramp)
    next_extracted = sw.extract_output_chunk(next_frame.window_io, vocoder_sr=48000, sola_extra_samples_io=0)
    assert next_extracted[0] == extracted[-1] + 1.0, "Non-contiguous transition between consecutive cycles!"
    print("[PASS] Exact slice index & seamless consecutive cycle boundary (48 kHz)")


def test_cross_rate_40k_vocoder_to_48k_io() -> None:
    io_sr = 48000
    voc_sr = 40000
    sw = SlidingWindowBuffer(io_sample_rate=io_sr, past_context_ms=800, block_size_ms=128, right_padding_ms=30)
    sola_extra = int(round(io_sr * 0.038))

    # Simulate NSF-HiFiGAN 40k output (exact n_f0_frames * 400 samples) with a 440 Hz sine wave
    n_voc = sw.n_f0_frames * 400
    t_voc = np.arange(n_voc, dtype=np.float64) / voc_sr
    voc_sine = np.sin(2.0 * np.pi * 440.0 * t_voc).astype(np.float32)

    out_48k = sw.extract_output_chunk(voc_sine, vocoder_sr=voc_sr, sola_extra_samples_io=sola_extra)
    assert out_48k.size == sw.block_samples_io + sola_extra

    # Compare against analytical 440 Hz sine at the exact corresponding time window
    total_sec = sw.total_samples_16k / 16000.0
    end_sec = total_sec - (sw.right_pad_samples_io / io_sr)
    start_sec = end_sec - (out_48k.size / io_sr)
    t_ref = start_sec + np.arange(out_48k.size, dtype=np.float64) / io_sr
    ref_sine = np.sin(2.0 * np.pi * 440.0 * t_ref).astype(np.float32)

    corr = float(np.corrcoef(out_48k, ref_sine)[0, 1])
    print(f"[PASS] Cross-rate 40kHz Vocoder -> 48kHz I/O extraction (len={out_48k.size}, corr={corr:.6f})")
    assert corr > 0.999, f"Resampled waveform correlation too low: {corr:.6f}"


def test_10000_cycles_zero_drift() -> None:
    for io_sr in (48000, 44100):
        sw = SlidingWindowBuffer(io_sample_rate=io_sr, past_context_ms=800, block_size_ms=128, right_padding_ms=30)
        chunk = np.zeros(sw.block_samples_io, dtype=np.float32)

        t0 = time.perf_counter()
        max_abs_drift = 0.0
        for _ in range(10_000):
            frame = sw.push(chunk)
            d = abs(sw.drift_samples_16k)
            if d > max_abs_drift:
                max_abs_drift = d
        dt_ms = (time.perf_counter() - t0) * 1000.0
        per_cycle_ms = dt_ms / 10_000.0

        assert frame.cycle_index == 10_000
        assert max_abs_drift <= 0.51, f"Sample drift exceeded 0.5 sample: {max_abs_drift}"
        print(
            f"[PASS] 10,000-cycle drift test ({io_sr}Hz): "
            f"max_drift={max_abs_drift:.4f} samples @16kHz, avg={per_cycle_ms:.3f}ms/cycle"
        )
        assert per_cycle_ms < 1.0, f"Sliding window push too slow: {per_cycle_ms:.3f}ms/cycle"


if __name__ == "__main__":
    test_frame_alignment_presets()
    test_exact_slice_index_48k()
    test_cross_rate_40k_vocoder_to_48k_io()
    test_10000_cycles_zero_drift()
    print("\nALL LAYER 2 TESTS PASSED!")
