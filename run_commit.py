#!/usr/bin/env python3
"""
run_commit.py - Execute a commit render with full safety gates.

This is the main entry point for creating production-quality Mandelbrot renders.
"""

import logging
import sys
import argparse
from pathlib import Path
import json
from datetime import datetime
import hashlib

from config import load_config, Config
from mandelbrot import (
    compute_mandelbrot_field,
    compute_iter_schedule,
    generate_zoom_path
)
from frame import FrameRenderer
from commit_executor import CommitExecutor
from trajectory_logger import TrajectoryLogger

log = logging.getLogger(__name__)


def generate_run_id(config) -> str:
    """
    Generate unique run ID from timestamp + config hash.
    """
    timestamp = datetime.utcnow().strftime("%Y-%m-%dT%H-%M-%SZ")
    
    # Hash key parameters
    config_str = json.dumps({
        'center_re': config.mandelbrot.center_re,
        'center_im': config.mandelbrot.center_im,
        'start_hw': config.mandelbrot.start_half_width,
        'end_hw': config.mandelbrot.end_half_width,
        'fps': config.render.fps,
        'duration': config.render.duration_sec,
    }, sort_keys=True)
    
    hash_short = hashlib.md5(config_str.encode()).hexdigest()[:6]
    
    return f"{timestamp}_{hash_short}"


def create_render_generator(config, renderer, traj_logger=None):
    """
    Generator that yields (frame_idx, frame) tuples.
    If traj_logger is provided, each frame's viewport state is logged.
    This is the core rendering logic.
    """
    # Generate zoom path
    path = generate_zoom_path(
        fps=config.render.fps,
        duration_sec=config.render.duration_sec,
        center_re=config.mandelbrot.center_re,
        center_im=config.mandelbrot.center_im,
        start_half_width=config.mandelbrot.start_half_width,
        end_half_width=config.mandelbrot.end_half_width,
        zoom_curve=config.schedule.zoom_curve
    )
    
    print(f"\nRendering {len(path)} frames...")
    
    # Optional: Run a probe to set normalization bounds
    if config.palette.vmin_strategy == "probe_percentile" or \
       config.palette.vmax_strategy == "probe_percentile":
        print("Running probe for normalization bounds...")
        
        # Sample a few frames
        probe_indices = [0, len(path) // 2, -1]
        probe_fields = []
        
        for idx in probe_indices:
            center, half_width = path[idx]
            max_iter = compute_iter_schedule(
                half_width,
                config.mandelbrot.start_half_width,
                config.schedule.iter_base,
                config.schedule.iter_per_octave,
                config.schedule.max_iter_cap
            )
            
            field, _ = compute_mandelbrot_field(
                width=config.render.width,
                height=config.render.height,
                center_re=center.real,
                center_im=center.imag,
                half_width=half_width,
                max_iter=max_iter,
                escape_radius=config.mandelbrot.escape_radius,
                dtype=config.mandelbrot.dtype,
                method=config.mandelbrot.method,
                eps=config.mandelbrot.eps,
                clamp_min_dist=config.mandelbrot.clamp_min_dist
            )
            
            probe_fields.append(field)
        
        # Set bounds from probe
        import numpy as np
        combined_field = np.concatenate([f.ravel() for f in probe_fields])
        renderer.set_probe_bounds(combined_field)
        
        print(f"✓ Probe bounds set: vmin={renderer.vmin_probe:.4f}, vmax={renderer.vmax_probe:.4f}")
    
    # Main render loop
    for frame_idx, (center, half_width) in enumerate(path):
        # Compute iteration count based on zoom depth
        max_iter = compute_iter_schedule(
            half_width,
            config.mandelbrot.start_half_width,
            config.schedule.iter_base,
            config.schedule.iter_per_octave,
            config.schedule.max_iter_cap
        )
        
        # Compute Mandelbrot field
        field, metadata = compute_mandelbrot_field(
            width=config.render.width,
            height=config.render.height,
            center_re=center.real,
            center_im=center.imag,
            half_width=half_width,
            max_iter=max_iter,
            escape_radius=config.mandelbrot.escape_radius,
            dtype=config.mandelbrot.dtype,
            method=config.mandelbrot.method,
            eps=config.mandelbrot.eps,
            clamp_min_dist=config.mandelbrot.clamp_min_dist
        )
        
        # Render to RGB
        frame = renderer.render(field)

        # ── log trajectory step ──
        if traj_logger is not None:
            traj_logger.log_step(
                frame_idx=frame_idx,
                center_re=center.real,
                center_im=center.imag,
                half_width=half_width,
                max_iter=max_iter,
                metadata=metadata,
                action="zoom",
            )
        
        yield frame_idx, frame


def main():
    parser = argparse.ArgumentParser(
        description="Execute commit render with safety gates"
    )
    parser.add_argument(
        '--config',
        type=str,
        default='example_config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Override output directory'
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Validate config without rendering'
    )
    
    args = parser.parse_args()
    
    # ── Set up logging ──
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-5s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    # Load and validate config
    print(f"Loading config from: {args.config}")
    config = load_config(args.config)
    if not isinstance(config, Config):
        log.error("[checkpoint] load_config returned %s instead of Config", type(config).__name__)
        print(f"❌ load_config returned unexpected type: {type(config).__name__}", file=sys.stderr)
        return 1
    log.info("[checkpoint] config loaded successfully")
    
    # Validate for commit
    print("\nRunning preflight validation...")
    try:
        config.validate_for_commit()
    except ValueError as e:
        log.error("[checkpoint] config validation failed: %s", e)
        print(f"\n❌ Configuration invalid: {e}", file=sys.stderr)
        return 1
    
    if args.dry_run:
        print("\n✓ Dry run successful - configuration valid")
        return 0
    
    # Generate run ID
    run_id = generate_run_id(config)
    print(f"\nRun ID: {run_id}")
    
    # Set up output directory
    if args.output_dir:
        artifacts_dir = Path(args.output_dir) / run_id
    else:
        artifacts_dir = Path(config.paths.artifacts_dir) / run_id
    
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    print(f"Artifacts directory: {artifacts_dir}")
    
    # Save run manifest
    manifest_path = artifacts_dir / "run_manifest.json"
    manifest = {
        'run_id': run_id,
        'mode': 'commit',
        'config': config.to_dict(),
        'timestamps': {
            'start': datetime.utcnow().isoformat()
        }
    }
    
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)
    
    print(f"✓ Manifest written: {manifest_path}")
    
    # Initialize renderer
    log.info("[checkpoint] initializing FrameRenderer")
    print("\nInitializing renderer...")
    renderer = FrameRenderer(
        palette_name=config.palette.name,
        lut_size=config.palette.lut_size,
        gamma=config.palette.gamma,
        vmin_strategy=config.palette.vmin_strategy,
        vmax_strategy=config.palette.vmax_strategy,
        vmin_percentile=config.palette.vmin_percentile,
        vmax_percentile=config.palette.vmax_percentile
    )
    
    log.info("[checkpoint] FrameRenderer created, palette=%s", config.palette.name)

    # Initialize trajectory logger (append-only JSONL — never overwrites)
    traj_logger = TrajectoryLogger(
        output_dir=artifacts_dir,
        run_id=run_id,
        source="agent",
    )
    log.info("[checkpoint] TrajectoryLogger writing to %s", traj_logger.path)

    # Create executor
    executor = CommitExecutor(config, run_id, artifacts_dir)
    
    # Execute render
    print("\n" + "="*60)
    print("STARTING COMMIT RENDER")
    print("="*60)
    
    try:
        # Create generator (with trajectory logging)
        render_gen = create_render_generator(config, renderer, traj_logger=traj_logger)
        
        # Execute
        results = executor.execute(lambda: render_gen)
        
        # Close trajectory logger
        traj_logger.close()
        results['trajectory_path'] = str(traj_logger.path)
        results['trajectory_steps'] = traj_logger.step_count
        log.info("[checkpoint] trajectory saved: %d steps -> %s",
                 traj_logger.step_count, traj_logger.path)

        # Save results
        metrics_path = artifacts_dir / "metrics.json"
        with open(metrics_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        # Update manifest
        manifest['timestamps']['end'] = datetime.utcnow().isoformat()
        manifest['results'] = results
        
        with open(manifest_path, 'w') as f:
            json.dump(manifest, f, indent=2)
        
        # Final report
        print("\n" + "="*60)
        if results['success']:
            print("✓ COMMIT RENDER SUCCESSFUL")
            print(f"  Video: {results['video_path']}")
            print(f"  Frames: {results['frames_written']}/{results['total_frames_expected']}")
            print(f"  Duration: {results['elapsed_sec']:.1f}s")
            print(f"  FPS: {results['fps_actual']:.1f}")
        else:
            print("❌ COMMIT RENDER FAILED")
            print(f"  {results['verification'].get('error', 'Unknown error')}")
        print("="*60)
        
        return 0 if results['success'] else 1
        
    except Exception as e:
        traj_logger.close()  # flush whatever was written so far
        print(f"\n❌ FATAL ERROR: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        
        # Update manifest with error
        manifest['timestamps']['end'] = datetime.utcnow().isoformat()
        manifest['error'] = str(e)
        
        with open(manifest_path, 'w') as f:
            json.dump(manifest, f, indent=2)
        
        return 1


if __name__ == '__main__':
    sys.exit(main())