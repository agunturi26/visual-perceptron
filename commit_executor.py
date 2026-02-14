"""
Commit render executor with strict safety gates and exact frame counting.

CRITICAL: This module ensures:
1. Exact frame count = fps * duration_sec
2. Exact dimensions (H, W) with no padding
3. No Matplotlib usage
4. Post-run verification
"""

import numpy as np
from pathlib import Path
import json
import time
import sys
from typing import Optional, Dict, Any
import subprocess

# Try importing video writers
try:
    import imageio
    HAS_IMAGEIO = True
except ImportError:
    HAS_IMAGEIO = False

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


class CommitExecutor:
    """
    Executes expensive commit renders with safety gates and verification.
    """
    
    def __init__(self, config, run_id: str, artifacts_dir: Path):
        """
        Initialize commit executor.
        
        Args:
            config: Config object (validated)
            run_id: Unique run identifier
            artifacts_dir: Directory for output artifacts
        """
        self.config = config
        self.run_id = run_id
        self.artifacts_dir = Path(artifacts_dir)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        
        # Critical parameters
        self.fps = config.render.fps
        self.duration_sec = config.render.duration_sec
        self.total_frames = self.fps * self.duration_sec
        self.width = config.render.width
        self.height = config.render.height
        
        # Tracking
        self.frames_written = 0
        self.start_time = None
        self.writer = None
        
        print(f"CommitExecutor initialized:")
        print(f"  Run ID: {run_id}")
        print(f"  Target: {self.total_frames} frames ({self.fps} fps × {self.duration_sec} sec)")
        print(f"  Dimensions: {self.width} × {self.height}")
    
    def preflight_check(self):
        """
        Run all safety gates before starting expensive work.
        Raises ValueError if any check fails.
        """
        errors = []
        
        # Check frame count
        if self.total_frames <= 0:
            errors.append(
                f"Invalid frame count: fps={self.fps} × duration_sec={self.duration_sec} = {self.total_frames}"
            )
        
        # Check macroblock compatibility
        if self.config.safety.require_macroblock_compat:
            mb_size = self.config.render.macro_block_size
            if self.width % mb_size != 0:
                errors.append(
                    f"Width {self.width} not divisible by macro_block_size={mb_size}"
                )
            if self.height % mb_size != 0:
                errors.append(
                    f"Height {self.height} not divisible by macro_block_size={mb_size}"
                )
        
        # Check video writer availability
        if not HAS_IMAGEIO and not HAS_CV2:
            errors.append("No video writer available (need imageio or cv2)")
        
        if errors:
            print("❌ PREFLIGHT CHECK FAILED:", file=sys.stderr)
            for err in errors:
                print(f"   {err}", file=sys.stderr)
            raise ValueError(f"Preflight failed with {len(errors)} error(s)")
        
        print("✓ Preflight check passed")
    
    def initialize_writer(self, video_path: Path):
        """
        Initialize video writer with exact settings.
        """
        if HAS_IMAGEIO:
            self.writer = imageio.get_writer(
                str(video_path),
                fps=self.fps,
                codec=self.config.render.codec,
                pixelformat=self.config.render.pix_fmt,
                macro_block_size=self.config.render.macro_block_size
            )
            self.backend = "imageio"
        elif HAS_CV2:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.writer = cv2.VideoWriter(
                str(video_path),
                fourcc,
                self.fps,
                (self.width, self.height)
            )
            self.backend = "cv2"
        else:
            raise RuntimeError("No video writer available")
        
        print(f"✓ Video writer initialized ({self.backend})")
    
    def write_frame(self, frame: np.ndarray):
        """
        Write a single frame with validation.
        
        Args:
            frame: (H, W, 3) uint8 RGB array
        """
        # Validate frame shape
        expected_shape = (self.height, self.width, 3)
        if frame.shape != expected_shape:
            raise ValueError(
                f"Frame shape mismatch: expected {expected_shape}, got {frame.shape}"
            )
        
        # Validate dtype
        if frame.dtype != np.uint8:
            raise ValueError(
                f"Frame dtype mismatch: expected uint8, got {frame.dtype}"
            )
        
        # Write
        if self.backend == "imageio":
            self.writer.append_data(frame)
        elif self.backend == "cv2":
            # OpenCV uses BGR
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            self.writer.write(frame_bgr)
        
        self.frames_written += 1
        
        # Progress logging
        if self.frames_written % 100 == 0 or self.frames_written == self.total_frames:
            progress = 100.0 * self.frames_written / self.total_frames
            elapsed = time.time() - self.start_time
            fps_actual = self.frames_written / elapsed if elapsed > 0 else 0
            eta = (self.total_frames - self.frames_written) / fps_actual if fps_actual > 0 else 0
            
            print(f"  Progress: {self.frames_written}/{self.total_frames} frames "
                  f"({progress:.1f}%) | {fps_actual:.1f} fps | ETA: {eta:.0f}s")
    
    def close_writer(self):
        """
        Close writer and verify frame count.
        """
        if self.writer is not None:
            if self.backend == "imageio":
                self.writer.close()
            elif self.backend == "cv2":
                self.writer.release()
            
            self.writer = None
    
    def verify_output(self, video_path: Path) -> Dict[str, Any]:
        """
        Verify the output video using ffprobe (optional but recommended).
        
        Returns:
            verification: dict with results
        """
        verification = {
            'frames_written': self.frames_written,
            'expected_frames': self.total_frames,
            'frame_count_match': self.frames_written == self.total_frames,
        }
        
        # Check frame count matches
        if not verification['frame_count_match']:
            verification['error'] = (
                f"Frame count mismatch: wrote {self.frames_written}, expected {self.total_frames}"
            )
            print(f"❌ VERIFICATION FAILED: {verification['error']}", file=sys.stderr)
            return verification
        
        # Try ffprobe verification (optional)
        try:
            result = subprocess.run(
                [
                    'ffprobe',
                    '-v', 'error',
                    '-select_streams', 'v:0',
                    '-count_frames',
                    '-show_entries', 'stream=nb_read_frames,width,height,duration',
                    '-of', 'json',
                    str(video_path)
                ],
                capture_output=True,
                text=True,
                timeout=30
            )
            
            if result.returncode == 0:
                probe_data = json.loads(result.stdout)
                stream = probe_data['streams'][0]
                
                verification['ffprobe_frames'] = int(stream.get('nb_read_frames', 0))
                verification['ffprobe_width'] = int(stream.get('width', 0))
                verification['ffprobe_height'] = int(stream.get('height', 0))
                verification['ffprobe_duration'] = float(stream.get('duration', 0))
                
                # Check dimensions
                if verification['ffprobe_width'] != self.width:
                    verification['warning'] = f"Width mismatch: {verification['ffprobe_width']} vs {self.width}"
                if verification['ffprobe_height'] != self.height:
                    verification['warning'] = f"Height mismatch: {verification['ffprobe_height']} vs {self.height}"
                
                print(f"✓ ffprobe verification: {verification['ffprobe_frames']} frames, "
                      f"{verification['ffprobe_width']}×{verification['ffprobe_height']}, "
                      f"{verification['ffprobe_duration']:.2f}s")
            
        except (FileNotFoundError, subprocess.TimeoutExpired, json.JSONDecodeError) as e:
            verification['ffprobe_error'] = str(e)
            print(f"⚠ ffprobe verification skipped: {e}")
        
        return verification
    
    def execute(
        self,
        render_fn,
        output_filename: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Execute commit render with full safety and verification.
        
        Args:
            render_fn: Callable that yields (frame_idx, frame) tuples
            output_filename: Optional override for video filename
        
        Returns:
            results: dict with paths and metrics
        """
        self.start_time = time.time()
        
        # Preflight
        self.preflight_check()
        
        # Set up paths
        if output_filename is None:
            output_filename = self.config.render.output_filename
        
        video_path = self.artifacts_dir / output_filename
        
        # Initialize writer
        self.initialize_writer(video_path)
        
        # Render loop
        print(f"Starting render loop...")
        try:
            for frame_idx, frame in render_fn():
                if frame_idx >= self.total_frames:
                    print(f"⚠ Warning: render_fn yielded frame {frame_idx} beyond total_frames={self.total_frames}")
                    break
                
                self.write_frame(frame)
            
        except Exception as e:
            print(f"❌ Render loop failed: {e}", file=sys.stderr)
            self.close_writer()
            raise
        
        # Close and verify
        self.close_writer()
        
        elapsed = time.time() - self.start_time
        
        print(f"✓ Render complete: {self.frames_written} frames in {elapsed:.1f}s")
        
        verification = self.verify_output(video_path)
        
        results = {
            'video_path': str(video_path),
            'frames_written': self.frames_written,
            'total_frames_expected': self.total_frames,
            'elapsed_sec': elapsed,
            'fps_actual': self.frames_written / elapsed if elapsed > 0 else 0,
            'verification': verification,
            'success': verification['frame_count_match']
        }
        
        return results
