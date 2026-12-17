"""Download required pretrained base weights for RVC v2 Real-time.

Downloads into `assets/weights/`:
1. ContentVec 768-dim (HuggingFace safetensors/transformers format, no fairseq needed on Windows)
2. RMVPE pitch extractor (`rmvpe.pt`)
3. Verifies FCPE weight availability via `torchfcpe`
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = ROOT / "assets" / "weights"


def download_contentvec(target_dir: Path) -> None:
    out_dir = target_dir / "contentvec-best"
    print(f"[1/3] Downloading ContentVec 768-dim -> {out_dir}")
    snapshot_download(
        repo_id="lengyue233/content-vec-best",
        local_dir=str(out_dir),
        allow_patterns=["*.json", "*.bin", "*.safetensors"],
    )
    print("      Done ContentVec.")


def download_rmvpe(target_dir: Path) -> None:
    print(f"[2/3] Downloading RMVPE -> {target_dir / 'rmvpe.pt'}")
    hf_hub_download(
        repo_id="lj1995/VoiceConversionWebUI",
        filename="rmvpe.pt",
        local_dir=str(target_dir),
    )
    print("      Done RMVPE.")


def check_fcpe() -> None:
    print("[3/3] Checking FCPE (bundled in torchfcpe)...")
    try:
        import torchfcpe  # noqa: F401

        print("      torchfcpe installed (FCPE weights bundled automatically).")
    except ImportError:
        print("      [WARN] torchfcpe chua duoc cai dat. Chay: pip install torchfcpe")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download RVC v2 base weights.")
    parser.add_argument("--skip-contentvec", action="store_true")
    parser.add_argument("--skip-rmvpe", action="store_true")
    args = parser.parse_args()

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    if not args.skip_contentvec:
        download_contentvec(WEIGHTS_DIR)
    if not args.skip_rmvpe:
        download_rmvpe(WEIGHTS_DIR)
    check_fcpe()
    print("\nHoan tat! Chay `python tests/check_env.py` de xac nhan.")


if __name__ == "__main__":
    main()
