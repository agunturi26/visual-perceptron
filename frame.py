"""
Frame rendering using LUT-based colormapping.
NO MATPLOTLIB in commit mode - direct NumPy to RGB conversion.
"""

import numpy as np
from typing import Tuple, Optional
import warnings


def create_colormap_lut(
    name: str = "viridis_like",
    lut_size: int = 1024,
    gamma: float = 1.0
) -> np.ndarray:
    """
    Create a color lookup table (LUT) for fast mapping.
    
    Args:
        name: Colormap name
        lut_size: Number of entries in LUT
        gamma: Gamma correction factor
    
    Returns:
        lut: (lut_size, 3) uint8 array
    """
    t = np.linspace(0, 1, lut_size)
    
    # Apply gamma
    if gamma != 1.0:
        t = np.power(t, gamma)
    
    if name == "viridis_like":
        # Approximation of viridis colormap
        r = np.clip(0.267 + 0.005 * t + 2.0 * (t - 0.5)**2, 0, 1)
        g = np.clip(0.005 + 1.5 * t - 0.4 * (t - 0.5)**2, 0, 1)
        b = np.clip(0.329 + 1.3 * t - 1.5 * (t - 0.5)**2, 0, 1)
    elif name == "inferno_like":
        r = np.clip(t**0.8, 0, 1)
        g = np.clip(1.8 * (t - 0.3)**2, 0, 1)
        b = np.clip(0.5 - 1.5 * (t - 0.7)**2, 0, 1)
    elif name == "hot":
        r = np.clip(3 * t, 0, 1)
        g = np.clip(3 * t - 1, 0, 1)
        b = np.clip(3 * t - 2, 0, 1)
    elif name == "grayscale":
        r = g = b = t
    else:
        # Default to viridis_like
        warnings.warn(f"Unknown colormap '{name}', using viridis_like")
        r = np.clip(0.267 + 0.005 * t + 2.0 * (t - 0.5)**2, 0, 1)
        g = np.clip(0.005 + 1.5 * t - 0.4 * (t - 0.5)**2, 0, 1)
        b = np.clip(0.329 + 1.3 * t - 1.5 * (t - 0.5)**2, 0, 1)
    
    lut = np.stack([r, g, b], axis=1)
    lut = (lut * 255).astype(np.uint8)
    
    return lut


def normalize_field(
    field: np.ndarray,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    vmin_percentile: float = 1.0,
    vmax_percentile: float = 99.5,
    vmin_strategy: str = "probe_percentile",
    vmax_strategy: str = "probe_percentile"
) -> np.ndarray:
    """
    Normalize field to [0, 1] range using percentile-based or fixed bounds.
    
    Args:
        field: Input field array
        vmin, vmax: Fixed bounds (if using "fixed" strategy)
        vmin_percentile, vmax_percentile: Percentile values for "probe_percentile"
        vmin_strategy: "fixed" or "probe_percentile"
        vmax_strategy: "fixed" or "probe_percentile"
    
    Returns:
        normalized: Array in [0, 1]
    """
    if vmin_strategy == "probe_percentile":
        vmin = np.percentile(field, vmin_percentile)
    elif vmin is None:
        vmin = np.min(field)
    
    if vmax_strategy == "probe_percentile":
        vmax = np.percentile(field, vmax_percentile)
    elif vmax is None:
        vmax = np.max(field)
    
    # Avoid division by zero
    if vmax <= vmin:
        vmax = vmin + 1e-10
    
    normalized = (field - vmin) / (vmax - vmin)
    normalized = np.clip(normalized, 0, 1)
    
    return normalized


def field_to_rgb(
    field: np.ndarray,
    lut: np.ndarray,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    vmin_percentile: float = 1.0,
    vmax_percentile: float = 99.5,
    vmin_strategy: str = "probe_percentile",
    vmax_strategy: str = "probe_percentile"
) -> np.ndarray:
    """
    Convert scalar field to RGB frame using LUT.
    
    This is the CRITICAL function for commit renders - NO MATPLOTLIB.
    
    Args:
        field: (H, W) float array
        lut: (lut_size, 3) uint8 color lookup table
        vmin, vmax: Normalization bounds
        vmin_percentile, vmax_percentile: Percentile bounds
        vmin_strategy, vmax_strategy: "fixed" or "probe_percentile"
    
    Returns:
        frame: (H, W, 3) uint8 RGB array
    """
    # Normalize to [0, 1]
    normalized = normalize_field(
        field,
        vmin=vmin,
        vmax=vmax,
        vmin_percentile=vmin_percentile,
        vmax_percentile=vmax_percentile,
        vmin_strategy=vmin_strategy,
        vmax_strategy=vmax_strategy
    )
    
    # Map to LUT indices
    lut_size = lut.shape[0]
    indices = (normalized * (lut_size - 1)).astype(np.int32)
    indices = np.clip(indices, 0, lut_size - 1)
    
    # Lookup colors
    frame = lut[indices]
    
    # Ensure correct shape and dtype
    assert frame.shape == (field.shape[0], field.shape[1], 3), \
        f"Frame shape mismatch: expected ({field.shape[0]}, {field.shape[1]}, 3), got {frame.shape}"
    assert frame.dtype == np.uint8, \
        f"Frame dtype mismatch: expected uint8, got {frame.dtype}"
    
    return frame


class FrameRenderer:
    """
    Stateful renderer that maintains colormap and normalization bounds.
    """
    
    def __init__(
        self,
        palette_name: str = "viridis_like",
        lut_size: int = 1024,
        gamma: float = 1.0,
        vmin_strategy: str = "probe_percentile",
        vmax_strategy: str = "probe_percentile",
        vmin_percentile: float = 1.0,
        vmax_percentile: float = 99.5,
        vmin_fixed: Optional[float] = None,
        vmax_fixed: Optional[float] = None
    ):
        """
        Initialize renderer with colormap and normalization settings.
        """
        self.lut = create_colormap_lut(palette_name, lut_size, gamma)
        self.vmin_strategy = vmin_strategy
        self.vmax_strategy = vmax_strategy
        self.vmin_percentile = vmin_percentile
        self.vmax_percentile = vmax_percentile
        self.vmin_fixed = vmin_fixed
        self.vmax_fixed = vmax_fixed
        
        # Cache probe-derived bounds
        self.vmin_probe = None
        self.vmax_probe = None
    
    def set_probe_bounds(self, field: np.ndarray):
        """
        Compute and cache normalization bounds from a probe field.
        """
        self.vmin_probe = np.percentile(field, self.vmin_percentile)
        self.vmax_probe = np.percentile(field, self.vmax_percentile)
    
    def render(self, field: np.ndarray) -> np.ndarray:
        """
        Render a field to RGB frame.
        
        Returns:
            frame: (H, W, 3) uint8 array - EXACT dimensions, NO padding
        """
        # Determine bounds
        vmin = None
        vmax = None
        
        if self.vmin_strategy == "fixed":
            vmin = self.vmin_fixed
        elif self.vmin_strategy == "probe_percentile" and self.vmin_probe is not None:
            vmin = self.vmin_probe
        
        if self.vmax_strategy == "fixed":
            vmax = self.vmax_fixed
        elif self.vmax_strategy == "probe_percentile" and self.vmax_probe is not None:
            vmax = self.vmax_probe
        
        frame = field_to_rgb(
            field,
            self.lut,
            vmin=vmin,
            vmax=vmax,
            vmin_percentile=self.vmin_percentile,
            vmax_percentile=self.vmax_percentile,
            vmin_strategy=self.vmin_strategy if vmin is None else "fixed",
            vmax_strategy=self.vmax_strategy if vmax is None else "fixed"
        )
        
        return frame
