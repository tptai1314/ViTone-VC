"""GPU Benchmarks & Unit Tests for Layer 3 (ContentVec, FCPE/RMVPE, FAISS+protect, NSF-HiFiGAN, ONNX FP16)."""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import faiss
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import AppConfig
from core.faiss_index import FaissIndexRetriever
from core.rvc_engine import RVCEngine


def test_faiss_index_rate_and_vietnamese_protect() -> None:
    rng = np.random.default_rng(42)
    bank = rng.standard_normal((1024, 768)).astype(np.float32)
    index = faiss.IndexFlatL2(768)
    index.add(bank)

    with tempfile.TemporaryDirectory() as tmp:
        idx_path = Path(tmp) / "test_vi.index"
        faiss.write_index(index, str(idx_path))

        retriever = FaissIndexRetriever(idx_path)
        assert retriever.is_loaded

        feats = torch.randn(1, 96, 768, device="cuda", dtype=torch.float16)
        pitchf = torch.zeros(1, 96, device="cuda", dtype=torch.float32)
        pitchf[:, 48:] = 220.0  # First half unvoiced (s, x, th, ph), second half voiced

        # index_rate = 0 -> untouched
        out0 = retriever.apply(feats, pitchf, index_rate=0.0, protect=0.35)
        assert torch.allclose(out0, feats)

        # protect = 0.0 -> unvoiced frames 100% preserved, voiced frames blended
        out_p0 = retriever.apply(feats, pitchf, index_rate=0.5, protect=0.0)
        assert torch.allclose(out_p0[:, :48, :], feats[:, :48, :], atol=1e-3), "Unvoiced consonants not protected!"
        assert not torch.allclose(out_p0[:, 48:, :], feats[:, 48:, :]), "Voiced frames should be indexed!"

        # Timing benchmark
        t0 = time.perf_counter()
        out_vi = retriever.apply(feats, pitchf, index_rate=0.5, protect=0.35)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert out_vi.shape == feats.shape and torch.isfinite(out_vi).all()
        print(f"[PASS] FAISS + index_rate + protect (1024x768, k=8): time={dt_ms:.2f}ms")


def test_full_layer234_gpu_benchmark_and_vram() -> None:
    cfg = AppConfig.from_yaml(ROOT / "configs" / "default_vi.yaml")
    engine = RVCEngine(cfg, init_dummy_if_no_model=True)
    b = engine.window.block_samples_io

    # Synthetic 220 Hz voiced speech-like block at 48 kHz
    t = np.arange(b, dtype=np.float64) / cfg.audio.sample_rate
    chunk = (0.4 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)

    for method in ("fcpe", "rmvpe"):
        engine.set_f0_method(method)
        engine.update_params(pitch_shift=10.0, formant_shift=0.0)
        _ = engine.infer_chunk(chunk)  # warm-up after switch
        torch.cuda.synchronize()

        gpu_times = []
        cv_times, f0_times, voc_times, sola_times = [], [], [], []
        vram_before = torch.cuda.memory_allocated() / (1024**2)

        for _ in range(15):
            out, m = engine.infer_chunk(chunk)
            assert out.shape == (b,) and out.dtype == np.float32
            assert np.all(np.isfinite(out))
            gpu_times.append(m.total_gpu_ms)
            cv_times.append(m.content_ms)
            f0_times.append(m.f0_ms)
            voc_times.append(m.vocoder_ms)
            sola_times.append(m.sola_ms)

        vram_after = torch.cuda.memory_allocated() / (1024**2)
        vram_res = torch.cuda.memory_reserved() / (1024**2)
        mean_gpu = float(np.mean(gpu_times))
        print(
            f"[PASS] PyTorch FP16 ({method:5s}, 40k): "
            f"GPU={mean_gpu:5.2f}ms (CV={np.mean(cv_times):.1f} + F0={np.mean(f0_times):.1f} + Voc={np.mean(voc_times):.1f}) | "
            f"SOLA={np.mean(sola_times):.1f}ms | VRAM alloc={vram_after:.0f}MB (res={vram_res:.0f}MB, delta={vram_after - vram_before:+.1f}MB)"
        )
        assert vram_res < 2560.0, f"VRAM reserved exceeded 2.5 GB budget: {vram_res:.0f} MB"
        assert abs(vram_after - vram_before) < 10.0, f"Potential VRAM leak: {vram_after - vram_before:+.1f} MB"
        if method == "fcpe":
            assert mean_gpu < 64.0, f"FCPE GPU inference ({mean_gpu:.1f}ms) exceeded 50% of 128ms block!"

    # Test duration-preserving Formant Shift (+2.0 and -2.0 semitones)
    engine.set_f0_method("fcpe")
    for fs in (2.0, -2.0):
        engine.update_params(pitch_shift=10.0, formant_shift=fs)
        out_fs, _ = engine.infer_chunk(chunk)
        assert out_fs.shape == (b,) and np.all(np.isfinite(out_fs))
    print("[PASS] Formant Shift (+2.0 / -2.0 semitones) preserves exact block duration")

    # Test ONNX Runtime CUDA FP16 Export & Inference Speed
    with tempfile.TemporaryDirectory() as tmp:
        onnx_path = Path(tmp) / "rvc_v2_40k_fp16.onnx"
        t_exp = time.perf_counter()
        engine.synthesizer.export_onnx(onnx_path, n_frames=engine.window.n_f0_frames)
        exp_sec = time.perf_counter() - t_exp

        engine.synthesizer.load_onnx(onnx_path, sr=40000)
        engine.update_params(pitch_shift=10.0, formant_shift=0.0)
        _ = engine.infer_chunk(chunk)  # warm-up ORT CUDA

        ort_voc_times = []
        ort_gpu_times = []
        for _ in range(10):
            out_ort, m_ort = engine.infer_chunk(chunk)
            assert out_ort.shape == (b,) and np.all(np.isfinite(out_ort))
            ort_voc_times.append(m_ort.vocoder_ms)
            ort_gpu_times.append(m_ort.total_gpu_ms)

        print(
            f"[PASS] ONNX Runtime CUDA FP16 (exported in {exp_sec:.1f}s): "
            f"Vocoder={np.mean(ort_voc_times):.2f}ms | Total GPU={np.mean(ort_gpu_times):.2f}ms"
        )


if __name__ == "__main__":
    test_faiss_index_rate_and_vietnamese_protect()
    test_full_layer234_gpu_benchmark_and_vram()
    print("\nALL LAYER 3 GPU & ONNX TESTS PASSED!")
