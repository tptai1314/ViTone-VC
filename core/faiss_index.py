"""Layer 3.3: FAISS Index Retrieval + Vietnamese `index_rate` & `protect` Controls.

- `index_rate`:
    * 0.0 - 0.2 when using foreign-language voice models so FAISS does not pull
      Vietnamese phonemes toward foreign accents.
    * 0.4 - 0.6 when using a model & `.index` fine-tuned on clean Vietnamese speech.
- `protect` (0.33 - 0.50):
    * Protects unvoiced consonants (s, x, th, ph, t, k) and breath by blending back
      pre-index ContentVec features wherever F0 == 0 (unvoiced frames).
"""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np
import torch


class FaissIndexRetriever:
    """Loads an RVC v2 `.index` file and blends retrieved features with `index_rate` & `protect`."""

    def __init__(self, index_path: str | Path | None = None) -> None:
        self.index_path: Path | None = None
        self._index: faiss.Index | None = None
        self._big_npy: np.ndarray | None = None
        if index_path:
            self.load(index_path)

    @property
    def is_loaded(self) -> bool:
        return self._index is not None and self._big_npy is not None

    def load(self, index_path: str | Path) -> None:
        path = Path(index_path)
        if not path.exists():
            raise FileNotFoundError(f"FAISS index not found: {path}")
        index = faiss.read_index(str(path))
        big_npy = index.reconstruct_n(0, index.ntotal)
        self._index = index
        self._big_npy = np.ascontiguousarray(big_npy, dtype=np.float32)
        self.index_path = path

    def unload(self) -> None:
        self._index = None
        self._big_npy = None
        self.index_path = None

    def apply(
        self,
        feats: torch.Tensor,
        pitchf: torch.Tensor,
        index_rate: float = 0.15,
        protect: float = 0.35,
        k: int = 8,
    ) -> torch.Tensor:
        """Apply FAISS retrieval (`index_rate`) and unvoiced consonant protection (`protect`).

        Args:
            feats: ContentVec features [1, T, 768] on GPU/CPU (fp16 or fp32).
            pitchf: Continuous F0 [1, T] (0.0 for unvoiced frames).
            index_rate: Retrieval blend weight in [0.0, 1.0].
            protect: Unvoiced consonant protection in [0.0, 0.5].
            k: Number of nearest neighbors (official RVC uses k=8).
        Returns:
            Blended features [1, T, 768] matching `feats.device` and `feats.dtype`.
        """
        index_rate = float(np.clip(index_rate, 0.0, 1.0))
        protect = float(np.clip(protect, 0.0, 0.5))

        if not self.is_loaded or index_rate <= 0.0:
            return feats

        assert self._index is not None and self._big_npy is not None

        # Keep clean pre-index features for Vietnamese unvoiced consonant protection
        feats0 = feats.clone() if protect < 0.5 else None

        npy = feats[0].detach().cpu().numpy().astype(np.float32, copy=False)
        score, ix = self._index.search(npy, k=min(k, self._index.ntotal))
        weight = np.square(1.0 / np.maximum(score, 1e-6))
        weight /= np.sum(weight, axis=1, keepdims=True)
        retrieved_np = np.sum(self._big_npy[ix] * np.expand_dims(weight, axis=2), axis=1)

        retrieved = torch.from_numpy(retrieved_np).unsqueeze(0).to(device=feats.device, dtype=feats.dtype)
        blended = retrieved * index_rate + feats * (1.0 - index_rate)

        # Official RVC v2 protect formula: preserve original unvoiced consonants (pitchf < 1 Hz)
        if feats0 is not None and protect < 0.5:
            pitchff = torch.where(
                pitchf > 0.0,
                torch.ones_like(pitchf, dtype=feats.dtype),
                torch.full_like(pitchf, protect, dtype=feats.dtype),
            ).unsqueeze(-1)
            blended = blended * pitchff + feats0 * (1.0 - pitchff)

        return blended.contiguous()
