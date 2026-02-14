# Visual Perceptron: Emergent Aesthetic Discovery in Multi-Agent Systems

A reproducible, tail-risk controlled system for multi-agent exploration of the Mandelbrot set using social learning, trust-based authority, and deterministic simulation. This project studies how distributed systems discover aesthetically interesting regions through emergent consensus, without central coordination.

## Overview

This system implements **distributed epistemology** and **spontaneous order**:

1. **Mandelbrot Environment**: Deterministic, high-dimensional rendering pipeline with exact provenance
2. **Multi-Agent Exploration**: Autonomous agents navigate parameter space using reward-driven policies and hierarchical lattice state space
3. **Social Learning**: Agents share observations, update beliefs through Bayesian trust dynamics, and form emergent expertise hierarchies
4. **Network Effects**: Social network topology (Erdős-Rényi, Barabási-Albert, Watts-Strogatz, modular) shapes discovery patterns and aesthetic preferences

### Key Design Principles

- **Distributed Authority**: Trust emerges from predictive accuracy, not formal assignment. Agents earn influence by reliably identifying interesting regions.
- **Worst-case safety**: Fail-fast validation, resource limits, tail-risk constraints
- **Reproducibility**: Every run creates a manifest with full provenance; deterministic execution ensures bitwise-identical replication given same seed
- **No Matplotlib in production**: Direct NumPy→RGB conversion for exact dimensions
- **Exact frame counts**: Enforced frame_count = fps × duration_sec
- **Codec-safe dimensions**: Width and height divisible by 16 (configurable)
- **Philosophical grounding**: See `.github/copilot-instructions.md` and project papers for emergent order theory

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
python run_commit.py --config example_config.yaml

# Dry run (validate config only)
python run_commit.py --config myconfig.yaml --dry-run

# Custom output directory
python run_commit.py --config myconfig.yaml --output-dir ./my_renders
```

### Configuration

Edit `example_config.yaml` or create your own:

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
├── config.py              # Configuration loading and validation
├── mandelbrot.py          # Field computation, distance estimator, Mandelbrot math
├── frame.py               # LUT-based RGB conversion (NO Matplotlib)
├── run_commit.py          # Main commit render script
├── commit_executor.py     # Safety gates and frame counting
├── example_config.yaml    # Configuration template
├── requirements.txt       # Python dependencies
├── README.md              # This file
└── .github/
    └── copilot-instructions.md  # AI agent guidelines and architecture context
```

**Planned components** (marked TODO in codebase):
- Atlas Model: Random forest for interestingness/cost prediction
- Registry: Database of all runs for meta-learning and trajectory analysis
- Obsidian Integration: Auto-generated notes and next-action prompts

## Workflow

### Execution Modes

**Commit Render (main workflow):**
- Full resolution (960×544 default)
- Complete frame sequence (30s @ 25fps = 750 frames)
- Adaptive iteration scheduling based on zoom depth
- No overlays, no captions, codec-safe output
- Verified frame count and dimensions
- Full manifest and metrics logged
- Deterministic: identical output given same config + seed

**Planned modes:**
- **Probe**: Low resolution, sparse sampling for cheap exploration and atlas training
- **Interactive Explorer**: Manual navigation with human-in-the-loop discovery validation
- **Trajectory Analysis**: Post-hoc analysis of agent paths, trust dynamics, and consensus formation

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

## Advanced Features

### For AI Agents
- **Copilot Instructions** (`.github/copilot-instructions.md`): Comprehensive guide to architecture, workflows, and conventions for AI coding agents
- **OpenClaw Integration**: (Experimental) Deploy with OpenClaw for distributed task execution and monitoring
  - Dashboard: `http://127.0.0.1:18789` (when running locally)
  - Docs: https://docs.openclaw.ai/

### Planned Capabilities
- **Atlas Model**: Random forest prediction of interestingness and compute cost
- **Proposal System**: Constrained optimization to select next candidates
- **Obsidian Integration**: Auto-generate notes with "next action" prompts
- **Registry**: Queryable database of all runs for meta-learning and trajectory analysis
- **Multi-Agent Simulation**: Distributed agents with social learning, emerging trust hierarchies, and network-topology-dependent discovery patterns

## Testing & Validation

```bash
# Validate configuration without rendering
python run_commit.py --config your_config.yaml --dry-run

# Run tests (when implemented)
pytest tests/

# Check reproducibility
python run_commit.py --config config.yaml --seed 42
python run_commit.py --config config.yaml --seed 42  # Should produce identical output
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

## Documentation & References

### For Developers & AI Agents
- **`.github/copilot-instructions.md`**: Architecture, workflows, conventions, and troubleshooting for AI agents
- **`README.md`**: This file—overview and quick start
- **`config.py`**: Configuration schema and validation logic
- **Project Papers**: (In LaTeX sources)
  - "Emergent Aesthetic Discovery in Multi-Agent Fractal Exploration: How Social Networks Find Beauty"
  - "Order Without Law: How Societies Self-Organize Through Trust, Authority, and Emergent Norms"


## Trajectory Recording & Analysis

Every render writes an **append-only JSONL file** to preserve agent and human exploration paths for analysis and video retrospectives.

### Output Files

Each run in `workspace/artifacts/<run_id>/` includes:

- **`trajectories.jsonl`** — Append-only ledger of all viewport states, one JSON line per frame:
  ```json
  {"_type":"session_start","run_id":"2026-02-14T..._abc123","source":"agent",...}
  {"_type":"step","run_id":"...","frame_idx":0,"center_re":-0.74,...,"metadata":{...}}
  {"_type":"step","run_id":"...","frame_idx":1,...}
  {"_type":"session_end","run_id":"...","steps_logged":750,...}

Never overwrites: Multiple runs append to the same trajectories.jsonl; session headers allow filtering.
Multi-source support: source field distinguishes "agent", "human", "probe", or "replay".

Read Trajectories

from trajectory_logger import read_trajectory, filter_steps

# Load all records from a JSONL file
records = read_trajectory("workspace/artifacts/run_123/trajectories.jsonl")

# Filter to only exploration steps from a specific run
steps = filter_steps(records, source="agent", run_id="2026-02-14T...")

# Access frame viewport data
for step in steps:
    print(f"Frame {step['frame_idx']}: center=({step['center_re']}, {step['center_im']}), "
          f"half_width={step['half_width']}, max_iter={step['max_iter']}")

### Community & Support
- **OpenClaw Docs**: https://docs.openclaw.ai/ (for distributed execution)
- **Issue Tracker**: [GitHub Issues] (when available)
- **Discussion**: Distributed systems, social learning, computational aesthetics

## License

[Specify your license]
