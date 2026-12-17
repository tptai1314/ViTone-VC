"""Unit, waveform-continuity & Layer 2+4 integration tests for Layer 4 (SOLA)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.sliding_window import SlidingWindowBuffer
from core.sola import SolaCrossfader


def _max_boundary_jump(signal: np.ndarray, block_size: int) -> float:
    """Measure worst sample-to-sample jump across all chunk boundaries."""
    jumps = []
    for pos in range(block_size, signal.size - 1, block_size):
        jumps.append(float(abs(signal[pos] - signal[pos - 1])))
    return max(jumps) if jumps else 0.0


def test_sola_eliminates_phase_jump_clicks_on_sine() -> None:
    sr = 48000
    freq = 220.0  # Typical speech fundamental frequency (~220 Hz)
    sola_on = SolaCrossfader(sample_rate=sr, block_size_ms=128, crossfade_ms=38, search_ms=10, enabled=True)
    sola_off = SolaCrossfader(sample_rate=sr, block_size_ms=128, crossfade_ms=38, search_ms=10, enabled=False)

    b = sola_on.block_size
    req = sola_on.required_input_samples
    rng = np.random.default_rng(123)

    out_on_list = []
    out_off_list = []
    sola_times = []
    corrs = []

    # Generate 25 chunks, each with a random artificial phase jump up to +/- 4 ms
    # (simulating vocoder phase jitter between independent RVC chunk inferences)
    for k in range(25):
        phase_jitter_sec = float(rng.uniform(-0.004, 0.004))
        t0_sec = (k * b - sola_on.crossfade_len) / sr + phase_jitter_sec
        t = t0_sec + np.arange(req, dtype=np.float64) / sr
        chunk = np.sin(2.0 * np.pi * freq * t).astype(np.float32)

        res_on = sola_on.process(chunk)
        res_off = sola_off.process(chunk)
        assert res_on.audio.size == b
        out_on_list.append(res_on.audio)
        out_off_list.append(res_off.audio)
        if k >= 1:
            sola_times.append(res_on.sola_ms)
            corrs.append(res_on.correlation)

    sig_on = np.concatenate(out_on_list)
    sig_off = np.concatenate(out_off_list)

    # Analytical max sample-to-sample diff of 220 Hz sine at 48 kHz is 2*pi*220/48000 ≈ 0.0288
    jump_off = _max_boundary_jump(sig_off, b)
    jump_on = _max_boundary_jump(sig_on, b)
    mean_ms = float(np.mean(sola_times))
    mean_corr = float(np.mean(corrs))

    print(
        f"[PASS] SOLA Sine Phase-Jump Test: boundary_jump {jump_off:.4f} (no SOLA) -> "
        f"{jump_on:.4f} (with SOLA) | mean_corr={mean_corr:.5f} | mean_time={mean_ms:.3f}ms"
    )
    assert jump_off > 0.30, "Test setup should produce strong clicks without SOLA"
    assert jump_on < 0.04, f"SOLA boundary discontinuity too high: {jump_on:.4f}"
    assert mean_corr > 0.995, f"Expected near-perfect phase lock, got corr={mean_corr:.5f}"
    assert mean_ms < 2.0, f"SOLA too slow: {mean_ms:.3f}ms"


def test_sola_vietnamese_tone_glide_envelope() -> None:
    """Verify SOLA stays smooth on pitch-gliding speech-like waveform with varying loudness."""
    sr = 48000
    sola = SolaCrossfader(sample_rate=sr, block_size_ms=128, crossfade_ms=38, search_ms=10, enabled=True)
    b = sola.block_size
    req = sola.required_input_samples

    # Continuous pitch glide (150 Hz -> 320 Hz -> 180 Hz, mimicking Vietnamese tone contour)
    total_len = 40 * b + req + 1000
    t = np.arange(total_len, dtype=np.float64) / sr
    inst_freq = 220.0 + 90.0 * np.sin(2.0 * np.pi * 1.5 * t)
    phase = 2.0 * np.pi * np.cumsum(inst_freq) / sr
    envelope = (0.3 + 0.6 * np.abs(np.sin(2.0 * np.pi * 2.2 * t))).astype(np.float32)
    wave = (envelope * (0.7 * np.sin(phase) + 0.3 * np.sin(2.0 * phase))).astype(np.float32)

    rng = np.random.default_rng(7)
    stitched = []
    for k in range(35):
        jitter = int(rng.integers(-150, 150))  # +/- 3.1 ms jitter
        start = max(0, 300 + k * b + jitter)
        chunk = wave[start : start + req]
        res = sola.process(chunk)
        stitched.append(res.audio)

    out = np.concatenate(stitched)
    max_jump = _max_boundary_jump(out, b)
    print(f"[PASS] SOLA Tone-Glide Envelope Test: max_boundary_jump={max_jump:.4f} (finite={np.all(np.isfinite(out))})")
    assert np.all(np.isfinite(out))
    assert max_jump < 0.08, f"Unexpected discontinuity on tone glide: {max_jump:.4f}"


def test_layer2_plus_layer4_integration() -> None:
    """End-to-end test of SlidingWindowBuffer (Layer 2) -> SolaCrossfader (Layer 4) at 48k & 40k."""
    io_sr = 48000
    for voc_sr in (48000, 40000):
        sw = SlidingWindowBuffer(io_sample_rate=io_sr, past_context_ms=800, block_size_ms=128, right_padding_ms=30)
        sola = SolaCrossfader(sample_rate=io_sr, block_size_ms=128, crossfade_ms=38, search_ms=10, enabled=True)
        b = sw.block_samples_io

        # Feed 25 blocks of 260 Hz sine through Layer 2 -> simulated vocoder -> Layer 4
        t_all = np.arange(30 * b, dtype=np.float64) / io_sr
        src = (0.5 * np.sin(2.0 * np.pi * 260.0 * t_all)).astype(np.float32)

        emitted = []
        for k in range(25):
            frame = sw.push(src[k * b : (k + 1) * b])
            if voc_sr == io_sr:
                voc_out = frame.window_io
            else:
                # Resample window_io to 40k simulating 40k NSF-HiFiGAN output
                import soxr

                voc_out = soxr.resample(frame.window_io, io_sr, voc_sr, quality="HQ").astype(np.float32)

            chunk_plus = sw.extract_output_chunk(
                voc_out,
                vocoder_sr=voc_sr,
                sola_extra_samples_io=sola.extra_samples_needed,
            )
            res = sola.process(chunk_plus)
            assert res.audio.size == b
            emitted.append(res.audio)

        full_out = np.concatenate(emitted)
        # Skip initial startup transient (first 10 blocks while past_context fills)
        steady = full_out[10 * b :]
        jump = _max_boundary_jump(steady, b)
        print(f"[PASS] Layer 2 + Layer 4 Integration (vocoder={voc_sr}Hz): steady max_jump={jump:.4f}")
        assert jump < 0.04, f"Integration jump too high at {voc_sr}Hz: {jump:.4f}"


if __name__ == "__main__":
    test_sola_eliminates_phase_jump_clicks_on_sine()
    test_sola_vietnamese_tone_glide_envelope()
    test_layer2_plus_layer4_integration()
    print("\nALL LAYER 4 (SOLA) TESTS PASSED!")
