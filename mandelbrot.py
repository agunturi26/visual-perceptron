"""
Mandelbrot field computation with distance estimation.
Implements numerically stable computation with deterministic seeds.
"""

import numpy as np
from typing import Tuple, Optional, List
import time


def compute_mandelbrot_field(
    width: int,
    height: int,
    center_re: float,
    center_im: float,
    half_width: float,
    max_iter: int,
    escape_radius: float = 2.0,
    dtype: str = "complex128",
    method: str = "distance_estimator",
    eps: float = 1e-10,
    clamp_min_dist: float = 1e-12,
) -> Tuple[np.ndarray, dict]:
    """
    Compute Mandelbrot field for given parameters.
    
    Args:
        width, height: Output dimensions
        center_re, center_im: Complex center point
        half_width: Half-width of viewport in complex plane
        max_iter: Maximum iterations
        escape_radius: Escape threshold (typically 2.0)
        dtype: "complex64" or "complex128"
        method: "distance_estimator" or "escape_time"
        eps: Safety epsilon for log operations
        clamp_min_dist: Minimum distance clamp
    
    Returns:
        field: (height, width) float array (closeness metric)
        metadata: computation stats
    """
    start_time = time.time()
    
    # Set up complex grid
    complex_dtype = np.complex64 if dtype == "complex64" else np.complex128
    
    aspect = height / width
    y_range = half_width * aspect
    
    x = np.linspace(center_re - half_width, center_re + half_width, width, dtype=np.float64)
    y = np.linspace(center_im - y_range, center_im + y_range, height, dtype=np.float64)
    
    c = x[np.newaxis, :] + 1j * y[:, np.newaxis]
    c = c.astype(complex_dtype)
    
    if method == "distance_estimator":
        field, metadata = _distance_estimator(c, max_iter, escape_radius, eps, clamp_min_dist)
    else:
        field, metadata = _escape_time(c, max_iter, escape_radius)
    
    elapsed = time.time() - start_time
    metadata['compute_time_sec'] = elapsed
    metadata['method'] = method
    metadata['max_iter'] = max_iter
    metadata['dtype'] = dtype
    
    return field, metadata


def _distance_estimator(
    c: np.ndarray,
    max_iter: int,
    escape_radius: float,
    eps: float,
    clamp_min_dist: float
) -> Tuple[np.ndarray, dict]:
    """
    Distance estimator method for smooth boundary proximity.
    
    For escaped points, approximate distance to boundary:
        d ≈ |z| * log|z| / |dz/dc|
    
    Then map to closeness via:
        closeness = -log10(max(d, tiny))
    """
    z = np.zeros_like(c)
    dz = np.zeros_like(c)  # Derivative w.r.t. c
    
    escaped = np.zeros(c.shape, dtype=bool)
    iter_count = np.zeros(c.shape, dtype=np.int32)
    
    escape_radius_sq = escape_radius ** 2
    
    for i in range(max_iter):
        # Track which haven't escaped
        mask = ~escaped
        
        if not mask.any():
            break
        
        # Update derivative: dz/dc = 2*z*(dz/dc) + 1
        dz[mask] = 2.0 * z[mask] * dz[mask] + 1.0
        
        # Update z: z = z^2 + c
        z[mask] = z[mask]**2 + c[mask]
        
        # Check escape
        newly_escaped = mask & (np.abs(z)**2 > escape_radius_sq)
        escaped[newly_escaped] = True
        iter_count[newly_escaped] = i + 1
    
    # Compute distance estimate for escaped points
    dist = np.full(c.shape, np.nan, dtype=np.float64)
    
    if escaped.any():
        z_abs = np.abs(z[escaped])
        dz_abs = np.abs(dz[escaped])
        
        # Clamp to avoid log(0) and division by zero
        z_abs = np.maximum(z_abs, eps)
        dz_abs = np.maximum(dz_abs, eps)
        
        # Distance estimate: |z| * log|z| / |dz/dc|
        dist_escaped = z_abs * np.log(z_abs) / dz_abs
        dist_escaped = np.maximum(dist_escaped, clamp_min_dist)
        
        dist[escaped] = dist_escaped
    
    # For non-escaped points, use a conservative floor
    if (~escaped).any():
        if escaped.any():
            # Use minimum of escaped distances
            floor_val = np.nanmin(dist) * 0.1
        else:
            # Pathological case: nothing escaped
            floor_val = clamp_min_dist
        
        dist[~escaped] = floor_val
    
    # Map to closeness: higher = closer to boundary
    log_dist = np.log10(np.maximum(dist, eps))
    closeness = -log_dist
    
    # Compute metadata
    escaped_ratio = np.mean(escaped)
    mean_iter = np.mean(iter_count[escaped]) if escaped.any() else 0
    
    metadata = {
        'escaped_ratio': float(escaped_ratio),
        'mean_iter_escaped': float(mean_iter),
        'total_pixels': int(c.size),
        'escaped_pixels': int(np.sum(escaped)),
    }
    
    return closeness, metadata


def _escape_time(
    c: np.ndarray,
    max_iter: int,
    escape_radius: float
) -> Tuple[np.ndarray, dict]:
    """
    Simple escape time coloring (fallback method).
    """
    z = np.zeros_like(c)
    iter_count = np.zeros(c.shape, dtype=np.int32)
    escaped = np.zeros(c.shape, dtype=bool)
    
    escape_radius_sq = escape_radius ** 2
    
    for i in range(max_iter):
        mask = ~escaped
        if not mask.any():
            break
        
        z[mask] = z[mask]**2 + c[mask]
        newly_escaped = mask & (np.abs(z)**2 > escape_radius_sq)
        escaped[newly_escaped] = True
        iter_count[newly_escaped] = i + 1
    
    # Normalize to [0, 1] range
    field = iter_count.astype(np.float64) / max_iter
    
    escaped_ratio = np.mean(escaped)
    mean_iter = np.mean(iter_count[escaped]) if escaped.any() else 0
    
    metadata = {
        'escaped_ratio': float(escaped_ratio),
        'mean_iter_escaped': float(mean_iter),
        'total_pixels': int(c.size),
        'escaped_pixels': int(np.sum(escaped)),
    }
    
    return field, metadata


def compute_iter_schedule(
    half_width: float,
    start_half_width: float,
    iter_base: int,
    iter_per_octave: int,
    max_iter_cap: int
) -> int:
    """
    Compute max_iter based on zoom depth to control worst-case compute.
    
    zoom_octaves = log2(start_half_width / current_half_width)
    max_iter = iter_base + iter_per_octave * zoom_octaves
    """
    if half_width <= 0 or start_half_width <= 0:
        return iter_base
    
    zoom_octaves = np.log2(start_half_width / half_width)
    zoom_octaves = max(0, zoom_octaves)
    
    max_iter = int(iter_base + iter_per_octave * zoom_octaves)
    max_iter = min(max_iter, max_iter_cap)
    
    return max_iter


def smoothstep(t: float) -> float:
    """Smooth interpolation function: 3t^2 - 2t^3"""
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def generate_zoom_path(
    fps: int,
    duration_sec: int,
    center_re: float,
    center_im: float,
    start_half_width: float,
    end_half_width: float,
    zoom_curve: str = "smoothstep_exp"
) -> List[Tuple[complex, float]]:
    """
    Generate a smooth zoom path (center, half_width) for each frame.
    
    Returns:
        List of (center, half_width) tuples, one per frame
    """
    total_frames = fps * duration_sec
    center = complex(center_re, center_im)
    
    path = []
    
    for frame_idx in range(total_frames):
        t = frame_idx / max(1, total_frames - 1)  # 0 to 1
        
        if zoom_curve == "smoothstep_exp":
            # Smooth interpolation in log space
            t_smooth = smoothstep(t)
            log_start = np.log(start_half_width)
            log_end = np.log(end_half_width)
            log_hw = log_start + t_smooth * (log_end - log_start)
            half_width = np.exp(log_hw)
        else:
            # Linear in log space
            log_start = np.log(start_half_width)
            log_end = np.log(end_half_width)
            log_hw = log_start + t * (log_end - log_start)
            half_width = np.exp(log_hw)
        
        path.append((center, half_width))
    
    return path
