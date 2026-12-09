"""Static-image 2D DoDG + CLBP texture descriptor adapted from SPIC 2021.

Reference:
T. T. Nguyen, T. P. Nguyen, and F. Bouchara, "A novel filtering kernel based on
difference of derivative Gaussians with applications to dynamic texture
representation," Signal Processing: Image Communication, vol. 98, 2021.

Adapted for static 2D traffic-sign crops (XY plane only; no temporal XT/YT planes).
"""

from __future__ import annotations

import cv2
import numpy as np


def _build_riu2_lut() -> np.ndarray:
    """Build 256-entry lookup table for 8-neighbor rotation-invariant uniform LBP (10 bins)."""
    lut = np.empty(256, dtype=np.int32)
    for code in range(256):
        bits = [(code >> i) & 1 for i in range(8)]
        transitions = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
        lut[code] = sum(bits) if transitions <= 2 else 9
    return lut


_RIU2_LUT = _build_riu2_lut()


def _gaussian_partial_2d(sigma: float, order: int, axis: str, radius: int) -> np.ndarray:
    coords = np.arange(-radius, radius + 1, dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    s2 = float(sigma * sigma)
    g = (1.0 / (2.0 * np.pi * s2)) * np.exp(-(xx * xx + yy * yy) / (2.0 * s2))
    var = xx if axis == "x" else yy
    if order == 1:
        return (-var / s2) * g
    if order == 2:
        return ((var * var - s2) / (s2 * s2)) * g
    raise ValueError("order must be 1 or 2")


def build_dodg_kernels(
    sigma: float = 0.7,
    sigma_prime: float = 1.0,
    orders: tuple[int, ...] = (1, 2),
) -> list[tuple[int, str, np.ndarray]]:
    """Construct 2D DoDG kernels: DoDG_{sigma, sigma', d^k} = G_{sigma, d^k} - G_{sigma', d^k}."""
    if not (0.0 < sigma < sigma_prime):
        raise ValueError("Require 0 < sigma < sigma_prime")
    radius = max(2, int(np.ceil(3.0 * sigma_prime)))
    kernels: list[tuple[int, str, np.ndarray]] = []
    for order in orders:
        for axis in ("x", "y"):
            k1 = _gaussian_partial_2d(sigma, order, axis, radius)
            k2 = _gaussian_partial_2d(sigma_prime, order, axis, radius)
            kernels.append((order, axis, (k1 - k2).astype(np.float32)))
    return kernels


_DEFAULT_KERNELS = build_dodg_kernels(0.7, 1.0, (1, 2))
_NEIGHBOR_OFFSETS = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, 1), (1, 1), (1, 0),
    (1, -1), (0, -1),
]


def _clbp_riu2_hist(response: np.ndarray) -> np.ndarray:
    """Compute concatenated normalized CLBP_S (10), CLBP_M (10), and CLBP_C (2) histograms."""
    r = response.astype(np.float32)
    h, w = r.shape
    if h < 3 or w < 3:
        return np.zeros(22, dtype=np.float32)

    center = r[1:-1, 1:-1]
    s_code = np.zeros_like(center, dtype=np.int32)
    m_diffs = np.empty((8, center.shape[0], center.shape[1]), dtype=np.float32)

    for bit, (dy, dx) in enumerate(_NEIGHBOR_OFFSETS):
        nb = r[1 + dy : h - 1 + dy, 1 + dx : w - 1 + dx]
        diff = nb - center
        s_code |= ((diff >= 0.0).astype(np.int32) << bit)
        m_diffs[bit] = np.abs(diff)

    m_thresh = float(m_diffs.mean()) + 1e-6
    m_code = np.zeros_like(center, dtype=np.int32)
    for bit in range(8):
        m_code |= ((m_diffs[bit] >= m_thresh).astype(np.int32) << bit)

    s_bins = np.bincount(_RIU2_LUT[s_code].ravel(), minlength=10).astype(np.float32)
    m_bins = np.bincount(_RIU2_LUT[m_code].ravel(), minlength=10).astype(np.float32)

    c_mean = float(center.mean())
    c_pos = float(np.sum(center >= c_mean))
    c_neg = float(center.size - c_pos)
    c_bins = np.array([c_neg, c_pos], dtype=np.float32)

    s_bins /= max(1.0, float(s_bins.sum()))
    m_bins /= max(1.0, float(m_bins.sum()))
    c_bins /= max(1.0, float(c_bins.sum()))
    return np.concatenate([s_bins, m_bins, c_bins]).astype(np.float32)


def extract_dodg_clbp_features(gray: np.ndarray) -> np.ndarray:
    """Extract 2D DoDG + CLBP descriptor from a grayscale crop (176 dims for orders 1 & 2)."""
    gray_f = gray.astype(np.float32)
    parts: list[np.ndarray] = []
    for _, _, kernel in _DEFAULT_KERNELS:
        resp = cv2.filter2D(gray_f, cv2.CV_32F, kernel, borderType=cv2.BORDER_REFLECT_101)
        parts.append(_clbp_riu2_hist(resp))
        parts.append(_clbp_riu2_hist(np.abs(resp)))
    vec = np.concatenate(parts).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-6)
