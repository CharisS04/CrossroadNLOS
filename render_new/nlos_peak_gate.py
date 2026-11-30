"""Late-bin noise gate: only suppress background after bin 450."""

from __future__ import annotations

import numpy as np

# Keep bins [0, LATE_CUT); zero the rest (DENALI/one_pixel late bg ~450+)
LATE_CUT = 450


def gate_late_noise(cube: np.ndarray, late_cut: int = LATE_CUT) -> np.ndarray:
    """Return copy with bins >= late_cut set to 0."""
    if cube.ndim != 3:
        raise ValueError(f"cube must be HxWxT, got {cube.shape}")
    gated = np.array(cube, dtype=np.float32, copy=True)
    cut = min(int(late_cut), gated.shape[-1])
    gated[..., cut:] = 0.0
    return gated


def peak_after_late_gate(
    cube: np.ndarray,
    *,
    late_cut: int = LATE_CUT,
    min_peak_value: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Peak / energy on histograms with only late noise removed (bins >= late_cut).

    Returns:
      peak_bins: int32 (H,W), -1 if no peak
      energy: float32 (H,W) sum of gated hist
      valid: bool (H,W)
      gated: float32 (H,W,T)
    """
    gated = gate_late_noise(cube, late_cut=late_cut)
    h, w, t = gated.shape
    cut = min(int(late_cut), t)
    peak_bins = np.full((h, w), -1, dtype=np.int32)
    energy = gated.sum(axis=-1).astype(np.float32)
    valid = np.zeros((h, w), dtype=bool)

    for iy in range(h):
        for ix in range(w):
            seg = gated[iy, ix, :cut]
            if seg.size == 0:
                continue
            peak_val = float(seg.max())
            if peak_val < min_peak_value:
                continue
            peak_bins[iy, ix] = int(np.argmax(seg))
            valid[iy, ix] = True
    return peak_bins, energy, valid, gated


# Back-compat alias used by older call sites
def peak_in_expected_window(
    cube: np.ndarray,
    expected_bins: np.ndarray | None = None,
    *,
    half_width: int = 25,
    abs_lo: int = 40,
    abs_hi: int = 220,
    min_peak_value: float = 1e-8,
    use_first_peak: bool = True,
    rel_threshold: float = 0.35,
    late_cut: int = LATE_CUT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deprecated signature: now only gates bins >= late_cut (ignores expected window)."""
    return peak_after_late_gate(cube, late_cut=late_cut, min_peak_value=min_peak_value)
