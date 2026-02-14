# Visual Perceptron: Phronesis Learning System

A reproducible, tail-risk controlled system for exploring Mandelbrot parameter space using random forests and Obsidian knowledge management.

## Overview

This system implements a "phronesis loop" combining:

1. **Mandelbrot Environment**: Deterministic, high-dimensional rendering pipeline
2. **Atlas Perceptron**: Random forest models that learn to navigate parameter space
3. **Obsidian Integration**: Knowledge management and next-action selection

### Key Design Principles

- **Worst-case safety**: Fail-fast validation, resource limits, tail-risk constraints
- **Reproducibility**: Every run creates a manifest with full provenance
- **No Matplotlib in production**: Direct NumPy→RGB conversion for exact dimensions
- **Exact frame counts**: Enforced frame_count = fps × duration_sec
- **Codec-safe dimensions**: Width and height divisible by 16 (configurable)

## Quick Start

### Installation

```bash
# Clone or download this repository
cd visual-perceptron

# Install dependencies
pip install -r requirements.txt

# Or with conda:
conda env create -f environment.yml  # if provided
```

### Basic Usage

```bash
# Run a commit render with default config
python cli/run_commit.py --config config_templates/example_config.yaml

# Dry run (validate config only)
python cli/run_commit.py --config myconfig.yaml --dry-run

# Custom output directory
python cli/run_commit.py --config myconfig.yaml --output-dir ./my_renders
```

### Configuration

Edit `config_templates/example_config.yaml` or create your own:

```yaml
mandelbrot:
  center_re: -0.7436447860
  center_im: 0.1318252536
  start_half_width: 0.02
  end_half_width: 0.00001

render:
  fps: 25
  duration_sec: 30
  width: 960   # MUST be divisible by 16
  height: 544  # MUST be divisible by 16
```

**Critical constraints:**
- `width` and `height` must be divisible by `macro_block_size` (default: 16)
- `duration_sec × fps` determines exact frame count
- Set `dtype: "complex128"` for deep zooms (more stable than complex64)

## Architecture

```
visual-perceptron/
├── core/
│   └── config.py          # Configuration loading and validation
├── env/
│   └── mandelbrot.py      # Field computation, distance estimator
├── render/
│   └── frame.py           # LUT-based RGB conversion (NO Matplotlib)
├── cli/
│   ├── run_commit.py      # Main commit render script
│   ├── run_probe.py       # (TODO) Cheap probe execution
│   └── commit_executor.py # Safety gates and frame counting
├── metrics/
│   └── metrics.py         # (TODO) Interestingness/risk proxies
├── model/
│   └── atlas.py           # (TODO) Random forest training
├── registry/
│   └── registry.py        # (TODO) Run database
└── obsidian/
    └── note.py            # (TODO) Markdown note generation
```

## Workflow

### Two-Tier Execution

**Probe (cheap exploration):**
- Low resolution (256×256)
- Sparse frame sampling (16-32 frames)
- Fast iteration counts
- Compute interestingness/cost proxies
- Train/update atlas model

**Commit (expensive production):**
- Full resolution (960×544 default)
- Complete frame sequence (30s @ 25fps = 750 frames)
- Adaptive iteration scheduling
- No overlays, no captions, codec-safe
- Verified frame count and dimensions

### Safety Gates

Before any commit render starts:

✓ Frame count = fps × duration_sec  
✓ Dimensions divisible by macroblock size  
✓ max_iter bounded by schedule cap  
✓ Video writer available  

After render completes:

✓ Frames written = frames expected  
✓ ffprobe verification (optional)  
✓ Manifest and metrics saved  

## Output Structure

Each run creates:

```
workspace/artifacts/<run_id>/
├── run_manifest.json      # Full config + environment + timestamps
├── metrics.json           # Computed metrics + verification
├── video.mp4              # 30s@25fps, exact dimensions
└── preview_*.png          # (optional) Sample frames
```

## Common Issues and Solutions

### "Height/Width resizing warning"

**Cause**: Matplotlib adds padding, breaking exact dimensions  
**Solution**: This implementation uses direct NumPy rendering (no Matplotlib in commit mode)

### "1 second of footage instead of 30"

**Cause**: Frame loop terminates early or writes wrong count  
**Solution**: `CommitExecutor` enforces exact frame count and verifies post-render

### "Macroblock size mismatch"

**Cause**: Dimensions not divisible by 16  
**Solution**: Set `width` and `height` to multiples of 16, or set `macro_block_size: 1` (degrades quality)

### "Memory error on deep zoom"

**Cause**: Iteration count explodes at high magnification  
**Solution**: `compute_iter_schedule()` caps based on `max_iter_cap` config value

## Advanced Features (Planned)

- **Atlas Model**: Random forest prediction of interestingness and compute cost
- **Proposal System**: Constrained optimization to select next candidates
- **Obsidian Integration**: Auto-generate notes with "next action" prompts
- **Registry**: Queryable database of all runs for meta-learning
- **Probe Mode**: Fast parameter space exploration

## Testing

```bash
# Run tests (when implemented)
pytest tests/

# Test config validation
python cli/run_commit.py --config your_config.yaml --dry-run
```

## Configuration Reference

### Key Parameters

**Mandelbrot:**
- `center_re`, `center_im`: Complex plane coordinates
- `start_half_width`, `end_half_width`: Zoom range
- `dtype`: `complex64` (fast) or `complex128` (stable for deep zoom)
- `method`: `distance_estimator` (smooth boundaries) or `escape_time`

**Iteration Schedule:**
- `iter_base`: Minimum iterations
- `iter_per_octave`: Additional iterations per 2× zoom
- `max_iter_cap`: Hard ceiling (prevents runaway compute)

**Palette:**
- `name`: `viridis_like`, `inferno_like`, `hot`, `grayscale`
- `gamma`: Brightness adjustment
- `vmin/vmax_strategy`: `fixed` or `probe_percentile`

**Safety:**
- `require_macroblock_compat`: Enforce dimension divisibility (default: true)
- `max_walltime_sec_commit`: Hard timeout for commit renders
- `max_pred_time_p95`: Tail-risk constraint (with atlas model)

## Credits

Based on the technical specification documents:
- `AGENT_SPEC.md`: Core requirements and contracts
- Technical Design Documentation v0.1: Implementation-ready spec

## License

[Specify your license]
