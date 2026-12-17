"""Layer 4: Synchronous Overlap-Add (SOLA) Phase Alignment & Crossfade.

Eliminates audible boundary clicks/pops ("tách tách") between consecutive RVC chunks
by sliding the incoming chunk within a ~10 ms search window to maximize normalized
cross-correlation with the previous chunk's tail, then crossfading smoothly with a
raised-cosine window.

Geometry per cycle (at `sample_rate`):
    Input chunk length required: `block_size + crossfade_len + search_len`
    1. Search offset `tau` in [0, search_len] maximizing NCC(prev_tail, chunk[tau : tau + crossfade_len]).
    2. Align: `aligned = chunk[tau : tau + block_size + crossfade_len]`.
    3. Crossfade `aligned[:crossfade_len]` with `prev_tail` via raised-cosine (fade_in + fade_out = 1).
    4. Emit `aligned[:block_size]` (exact `block_size` samples).
    5. Store `prev_tail = aligned[block_size : block_size + crossfade_len]` for the next cycle.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.signal import correlate


@dataclass(frozen=True)
class SolaResult:
    """Output of a single SOLA step."""

    audio: np.ndarray       # Exact `block_size` mono float32 samples ready for output ring
    offset: int             # Optimal phase-alignment shift `tau` (samples)
    correlation: float      # Peak normalized cross-correlation in [-1, 1]
    sola_ms: float          # Processing time (ms)


class SolaCrossfader:
    """Fast CPU/FFT Synchronous Overlap-Add (SOLA) stitcher with normalized cross-correlation."""

    def __init__(
        self,
        sample_rate: int = 48000,
        block_size_ms: int = 128,
        crossfade_ms: int = 38,
        search_ms: int = 10,
        enabled: bool = True,
    ) -> None:
        if sample_rate <= 0 or block_size_ms <= 0:
            raise ValueError("sample_rate and block_size_ms must be > 0")
        if crossfade_ms <= 0 or search_ms < 0:
            raise ValueError("crossfade_ms must be > 0 and search_ms >= 0")

        self.sample_rate = int(sample_rate)
        self.block_size = int(round(self.sample_rate * block_size_ms / 1000.0))
        self.crossfade_len = int(round(self.sample_rate * crossfade_ms / 1000.0))
        self.search_len = int(round(self.sample_rate * search_ms / 1000.0))
        self.enabled = bool(enabled)

        if self.crossfade_len > self.block_size:
            raise ValueError(
                f"crossfade_len ({self.crossfade_len}) cannot exceed block_size ({self.block_size})."
            )

        # Raised-cosine (constant-sum: fade_in + fade_out == 1.0) minimizes amplitude dip
        # when blending phase-aligned correlated speech waveforms.
        t = np.linspace(0.0, np.pi, self.crossfade_len, endpoint=False, dtype=np.float32)
        self._fade_in = (0.5 * (1.0 - np.cos(t))).astype(np.float32)
        self._fade_out = (1.0 - self._fade_in).astype(np.float32)

        self._prev_tail = np.zeros(self.crossfade_len, dtype=np.float32)
        self._has_prev = False

    @property
    def extra_samples_needed(self) -> int:
        """Extra samples needed beyond `block_size` (pass to SlidingWindowBuffer.extract_output_chunk)."""
        return self.crossfade_len + self.search_len

    @property
    def required_input_samples(self) -> int:
        """Exact input length expected by `process()`."""
        return self.block_size + self.extra_samples_needed

    def reset(self) -> None:
        """Clear overlap state (call after silence bypass or stream restart)."""
        self._prev_tail.fill(0.0)
        self._has_prev = False

    def _find_best_offset(self, candidate_region: np.ndarray) -> tuple[int, float]:
        """Find shift `tau` in [0, search_len] maximizing normalized cross-correlation."""
        if not self._has_prev or self.search_len == 0:
            return 0, 1.0

        ref = self._prev_tail
        ref_energy = float(np.dot(ref, ref))
        if ref_energy < 1e-10:
            return 0, 0.0

        # candidate_region has length `crossfade_len + search_len`
        # `correlate(..., mode='valid', method='fft')` returns exact dot products for tau = 0..search_len
        dot = correlate(candidate_region, ref, mode="valid", method="fft").astype(np.float64, copy=False)

        # Compute exact sliding-window energy sum(candidate[tau : tau + L]^2) in O(N) via cumsum
        sq = candidate_region.astype(np.float64, copy=False) ** 2
        csum = np.empty(sq.size + 1, dtype=np.float64)
        csum[0] = 0.0
        np.cumsum(sq, out=csum[1:])
        L = self.crossfade_len
        cand_energy = csum[L : L + dot.size] - csum[: dot.size]

        denom = np.sqrt(np.maximum(cand_energy, 0.0) * ref_energy) + 1e-10
        ncc = dot / denom

        best_tau = int(np.argmax(ncc))
        best_corr = float(ncc[best_tau])
        return best_tau, best_corr

    def process(self, chunk_with_extra: np.ndarray) -> SolaResult:
        """Align phase and crossfade an incoming chunk of length `required_input_samples`."""
        t0 = time.perf_counter()
        x = np.ascontiguousarray(chunk_with_extra, dtype=np.float32).reshape(-1)
        if x.size != self.required_input_samples:
            raise ValueError(
                f"Expected {self.required_input_samples} samples "
                f"(block={self.block_size} + xfade={self.crossfade_len} + search={self.search_len}), "
                f"got {x.size}."
            )

        if not self.enabled:
            # Direct cut without SOLA (useful for A/B testing clicks vs smooth)
            out = x[self.crossfade_len : self.crossfade_len + self.block_size].copy()
            return SolaResult(
                audio=out,
                offset=0,
                correlation=0.0,
                sola_ms=(time.perf_counter() - t0) * 1000.0,
            )

        search_region = x[: self.crossfade_len + self.search_len]
        best_tau, best_corr = self._find_best_offset(search_region)

        aligned_end = best_tau + self.block_size + self.crossfade_len
        aligned = x[best_tau:aligned_end].copy()

        # Blend overlap region with previous tail
        if self._has_prev:
            aligned[: self.crossfade_len] = (
                self._prev_tail * self._fade_out + aligned[: self.crossfade_len] * self._fade_in
            )
        else:
            # First active chunk after silence: soft fade-in
            aligned[: self.crossfade_len] *= self._fade_in

        out = aligned[: self.block_size].copy()
        self._prev_tail[:] = aligned[self.block_size : self.block_size + self.crossfade_len]
        self._has_prev = True

        return SolaResult(
            audio=out,
            offset=best_tau,
            correlation=best_corr,
            sola_ms=(time.perf_counter() - t0) * 1000.0,
        )
