
# Copilot Instructions for visual-perceptron

## Project Overview
- **Purpose:** Enable emergent discovery in the Mandelbrot set and related fractals, using multi-agent simulation, social learning, and trust-based authority. The system is designed for reproducible, tail-risk controlled exploration, and supports both automated and human-in-the-loop workflows.
- **Philosophy:** The architecture is inspired by distributed epistemology and spontaneous order: knowledge, expertise, and aesthetic preferences emerge from agent interaction, not central control. See the project papers for the theoretical context (social learning, trust, network topology, and emergent norms).

## Architecture & Key Files
- **Configuration:** `config.py`, YAML templates (e.g., `example_config.yaml`)
- **Rendering:** `mandelbrot.py` (field computation), `frame.py` (NumPy→RGB, no Matplotlib in production)
- **Execution:** `run_commit.py` (main entry), `commit_executor.py` (safety, frame counting)
- **Artifacts:** Each run outputs a manifest, metrics, video, and optional previews in `workspace/artifacts/<run_id>/`

## Critical Workflows
- **Run a Commit Render:**
  ```bash
  python run_commit.py --config example_config.yaml
  ```
- **Dry Run (validate config):**
  ```bash
  python run_commit.py --config myconfig.yaml --dry-run
  ```
- **Output Directory:**
  ```bash
  python run_commit.py --config myconfig.yaml --output-dir ./my_renders
  ```
- **Testing:**
  ```bash
  pytest tests/
  ```

## Project-Specific Conventions
- **No Matplotlib in production:** Use direct NumPy→RGB conversion for exact frame dimensions.
- **Frame count:** Always `fps × duration_sec` (enforced by `CommitExecutor`).
- **Dimensions:** `width` and `height` must be divisible by 16 (default macroblock size).
- **Manifest:** Every run creates a manifest with full provenance.
- **Safety gates:** Pre- and post-render checks for frame count, dimensions, and resource limits.

## Multi-Agent and Social Learning Context
- **Distributed authority:** Trust is earned by predictive accuracy, not assigned. Agents update trust in others based on observed reliability, creating emergent expertise hierarchies.
- **Norms and consensus:** Shared standards (e.g., what counts as "interesting") emerge from local social learning, not top-down rules. Network topology (random, scale-free, small-world, modular) shapes the diversity and convergence of agent beliefs.
- **Reward functions:** Aesthetic "interestingness" is quantified by local variance and gradient energy in the fractal field, but can be extended or replaced for new experiments.
- **Reproducibility:** All runs are deterministic given the same config and seed. Artifacts include full provenance for scientific reproducibility.

## Integration & Extensibility
- **Atlas Model:** (Planned) Random forest for interestingness/cost prediction.
- **Obsidian:** (Planned) Auto-generate notes and next-action prompts.
- **Registry:** (Planned) Database of all runs for meta-learning.

## Troubleshooting & Patterns
- **Dimension errors:** Set `width`/`height` to multiples of 16 or adjust `macro_block_size`.
- **Frame count mismatch:** Check config and `CommitExecutor` logic.
- **Memory errors:** Use `complex128` dtype and cap `max_iter` for deep zooms.

## References
- See `README.md` for detailed config and workflow examples.
- Refer to `AGENT_SPEC.md` (if present) for core requirements/contracts.
- For philosophical and simulation context, see the project papers (LaTeX sources) on emergent order, trust, and collective discovery.

## Logging, Checkpoints & Trajectory Recording
- **Structured Logging:** All modules log to stderr with `[checkpoint]` markers at critical points. Use `python -c "import logging; logging.basicConfig(level=logging.DEBUG)"` to see all checkpoints.
- **Type Guards:** Every public function validates argument types and values on entry. Silent failures are impossible — wrong types raise `TypeError`, bad values raise `ValueError`.
- **Trajectory Logger (JSONL):** Each render run produces an append-only `trajectories.jsonl` file at `workspace/artifacts/<run_id>/trajectories.jsonl`:
  - Never overwrites (opened with `mode="a"`)
  - Session-bracketed: each run has `session_start` and `session_end` headers
  - One JSON line per frame: `frame_idx`, `center_re`, `center_im`, `half_width`, `max_iter`, `metadata`
  - Supports multi-run aggregation: filter by `run_id` or `source` (agent/human/probe/replay)
  - Usage: `from trajectory_logger import read_trajectory, filter_steps`

---

**Update this file as the project evolves.**
