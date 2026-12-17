"""Diagnostic script to verify Phase 0 setup: GPU/CUDA, ONNX, FAISS, WASAPI/ASIO, Virtual Mic, Weights."""

from __future__ import annotations

import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def section(title: str) -> None:
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def check_python() -> None:
    section("1. Python & OS")
    print(f"OS      : {platform.platform()}")
    print(f"Python  : {sys.version.split()[0]} ({sys.executable})")
    if sys.version_info < (3, 10) or sys.version_info >= (3, 12):
        print("[WARN] Khuyen nghi Python 3.10 - 3.11 de tuong thich tot nhat voi cac thu vien RVC.")


def check_torch() -> None:
    section("2. PyTorch & CUDA (GPU / FP16)")
    try:
        import torch

        print(f"torch version : {torch.__version__}")
        cuda_ok = torch.cuda.is_available()
        print(f"CUDA available: {cuda_ok}")
        if cuda_ok:
            props = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / (1024**3)
            print(f"GPU           : {props.name} ({vram_gb:.2f} GB VRAM)")
            print(f"CUDA runtime  : {torch.version.cuda}")
            # Quick FP16 sanity check
            x = torch.randn(256, 256, device="cuda", dtype=torch.float16)
            y = x @ x
            torch.cuda.synchronize()
            print(f"FP16 matmul   : OK (finite={bool(torch.isfinite(y).all().item())})")
            if vram_gb <= 4.5:
                print("[NOTE] GPU <= 4GB VRAM: App se chay mac dinh o FP16 + khoa FPS game de chua 15-20% GPU.")
        else:
            print("[FAIL] Khong phat hien CUDA GPU. Hay kiem tra ban torch CUDA.")
    except Exception as exc:
        print(f"[FAIL] Loi import torch: {exc}")


def check_runtime_libs() -> None:
    section("3. Core AI & Audio Libraries")
    checks = [
        ("onnxruntime", "ONNX Runtime"),
        ("faiss", "FAISS"),
        ("transformers", "HuggingFace Transformers (ContentVec)"),
        ("torchfcpe", "TorchFCPE (F0 Gaming)"),
        ("silero_vad", "Silero VAD"),
        ("sounddevice", "SoundDevice"),
        ("scipy", "SciPy"),
        ("yaml", "PyYAML"),
        ("customtkinter", "CustomTkinter"),
    ]
    for mod, label in checks:
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", "installed")
            print(f"[OK]   {label:38s} ({ver})")
        except Exception as exc:
            print(f"[MISS] {label:38s} -> {exc}")

    try:
        import onnxruntime as ort

        providers = ort.get_available_providers()
        print(f"ONNX Providers: {providers}")
        if "CUDAExecutionProvider" not in providers:
            print("[WARN] Thieu CUDAExecutionProvider trong onnxruntime-gpu.")
    except Exception:
        pass


def check_audio_devices() -> None:
    section("4. Audio Host APIs (WASAPI / ASIO) & Virtual Mic")
    try:
        from app.devices import find_virtual_mic_outputs, list_low_latency_devices

        devices = list_low_latency_devices()
        print(f"Low-latency devices (WASAPI/ASIO): {len(devices)}")
        for d in devices:
            tag = "[VIRTUAL]" if d.is_virtual else "         "
            print(
                f"  [{d.index:2d}] {tag} {d.host_api:14s} | "
                f"in:{d.max_input_channels} out:{d.max_output_channels} | "
                f"{int(d.default_samplerate):5d}Hz | "
                f"lat(in/out): {d.default_low_input_latency_ms:.1f}/{d.default_low_output_latency_ms:.1f}ms | {d.name}"
            )

        virtual_outs = find_virtual_mic_outputs()
        if virtual_outs:
            print("\n[OK] Da phat hien Mic ao (Virtual Cable) de day sang Discord/Game:")
            for v in virtual_outs:
                print(f"     -> [{v.index}] {v.name} ({v.host_api})")
        else:
            print(
                "\n[WARN] Chua thay VB-Cable / VoiceMeeter!\n"
                "       Hay cai VB-Cable (https://vb-audio.com/Cable/) hoac VoiceMeeter,\n"
                "       sau do khoi dong lai may de co 'CABLE Input' trong danh sach WASAPI."
            )
    except Exception as exc:
        print(f"[FAIL] Loi kiem tra thiet bi am thanh: {exc}")


def check_weights_and_config() -> None:
    section("5. Config & Pretrained Weights")
    try:
        from core.config import AppConfig

        cfg = AppConfig.from_yaml(ROOT / "configs" / "default_vi.yaml")
        print(
            f"[OK] Config loaded: preset={cfg.active_preset}, "
            f"window={cfg.layer2_window.total_window_ms}ms "
            f"(past={cfg.layer2_window.past_context_ms} + block={cfg.layer2_window.block_size_ms} + pad={cfg.layer2_window.right_padding_ms})"
        )
    except Exception as exc:
        print(f"[FAIL] Loi doc config: {exc}")

    weights_dir = ROOT / "assets" / "weights"
    expected = [
        ("contentvec", weights_dir / "contentvec-best"),
        ("rmvpe.pt", weights_dir / "rmvpe.pt"),
    ]
    for label, path in expected:
        status = "[OK]  " if path.exists() else "[MISS]"
        print(f"{status} {label:16s} -> {path.relative_to(ROOT)}")

    models_dir = ROOT / "assets" / "models"
    pth_files = list(models_dir.glob("*.pth"))
    print(f"User voice models (.pth) in assets/models/: {len(pth_files)}")
    if not pth_files:
        print("       (Hay chep 1 file .pth + .index mau vao assets/models/ de test Tang 3)")


if __name__ == "__main__":
    check_python()
    check_torch()
    check_runtime_libs()
    check_audio_devices()
    check_weights_and_config()
