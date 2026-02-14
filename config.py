"""
Core configuration loading and validation.
Enforces worst-case safety constraints and fail-fast validation.
"""

import logging
import json
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field, fields, asdict
import sys

log = logging.getLogger(__name__)


@dataclass
class ProjectConfig:
    """Project-level configuration."""
    name: str = "visual-perceptron"
    run_tag: Optional[str] = None
    seed: int = 42


@dataclass
class PathsConfig:
    """File system paths."""
    workspace_dir: str = "./workspace"
    artifacts_dir: str = "./workspace/artifacts"
    registry_path: str = "./workspace/runs_registry.parquet"
    models_dir: str = "./workspace/models"
    obsidian_vault: Optional[str] = None


@dataclass
class RenderConfig:
    """Rendering parameters with strict codec compatibility."""
    fps: int = 25
    duration_sec: int = 30
    width: int = 960  # Must be divisible by 16
    height: int = 544  # Must be divisible by 16
    codec: str = "libx264"
    pix_fmt: str = "yuv420p"
    macro_block_size: int = 16
    output_filename: str = "video.mp4"
    
    def validate_commit(self):
        """Enforce strict macroblock compatibility for commit renders."""
        errors = []
        
        if self.width % self.macro_block_size != 0:
            errors.append(
                f"width={self.width} not divisible by macro_block_size={self.macro_block_size}"
            )
        
        if self.height % self.macro_block_size != 0:
            errors.append(
                f"height={self.height} not divisible by macro_block_size={self.macro_block_size}"
            )
        
        if self.macro_block_size == 1:
            errors.append(
                "macro_block_size=1 requires explicit override flag (degrades quality)"
            )
        
        if errors:
            raise ValueError(
                f"Commit render validation failed:\n  " + "\n  ".join(errors)
            )


@dataclass
class MandelbrotConfig:
    """Mandelbrot computation parameters."""
    center_re: float = -0.5
    center_im: float = 0.0
    start_half_width: float = 2.0
    end_half_width: float = 0.001
    escape_radius: float = 2.0
    dtype: str = "complex128"  # complex64 for probes, complex128 for commits
    method: str = "distance_estimator"  # or "escape_time"
    eps: float = 1e-10  # Safety clamp for log operations
    clamp_min_dist: float = 1e-12


@dataclass
class ScheduleConfig:
    """Iteration schedule tied to zoom depth."""
    zoom_curve: str = "smoothstep_exp"
    iter_base: int = 256
    iter_per_octave: int = 64
    max_iter_cap: int = 4096  # Hard ceiling


@dataclass
class PaletteConfig:
    """Color mapping configuration."""
    name: str = "viridis_like"
    gamma: float = 1.0
    vmin_strategy: str = "probe_percentile"  # or "fixed"
    vmax_strategy: str = "probe_percentile"
    vmin_percentile: float = 1.0
    vmax_percentile: float = 99.5
    lut_size: int = 1024


@dataclass
class ProbeConfig:
    """Probe execution settings (cheap exploration)."""
    enabled: bool = True
    width: int = 256
    height: int = 256
    frames_sampled: int = 16
    iter_scale: float = 0.5  # Multiply iter schedule
    candidates_per_round: int = 10


@dataclass
class CommitConfig:
    """Commit execution settings (expensive cinematic renders)."""
    enabled: bool = True
    write_previews: bool = True
    preview_frame_indices: List[int] = field(default_factory=lambda: [0, -1])
    audio: str = "none"


@dataclass
class MetricsConfig:
    """Metrics computation settings."""
    compute_edge_density: bool = True
    compute_entropy_proxy: bool = True
    compute_flicker_proxy: bool = True
    compute_cost: bool = True
    store_per_frame: bool = False  # Memory intensive


@dataclass
class AtlasConfig:
    """Atlas model (random forest) configuration."""
    model_type: str = "random_forest"
    n_estimators: int = 100
    max_depth: Optional[int] = None
    min_samples_leaf: int = 5
    feature_set: str = "params_plus_descriptors"
    quantiles: List[float] = field(default_factory=lambda: [0.5, 0.9, 0.95])
    objective: str = "maximize_interest_subject_to_risk"


@dataclass
class ObsidianConfig:
    """Obsidian integration settings."""
    enabled: bool = False
    runs_dir: str = "Runs/{year}/{month}"
    template_path: Optional[str] = None
    note_naming: str = "run_{run_id}.md"


@dataclass
class SafetyConfig:
    """Hard safety constraints and resource limits."""
    require_macroblock_compat: bool = True
    max_walltime_sec_probe: int = 300  # 5 minutes
    max_walltime_sec_commit: int = 3600  # 1 hour
    max_memory_mb: int = 8192
    max_pred_time_p95: Optional[float] = None
    max_pred_flicker_p95: Optional[float] = None
    min_pred_interest_p50: Optional[float] = None


@dataclass
class Config:
    """Top-level configuration container."""
    project: ProjectConfig = field(default_factory=ProjectConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    mandelbrot: MandelbrotConfig = field(default_factory=MandelbrotConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    palette: PaletteConfig = field(default_factory=PaletteConfig)
    probe: ProbeConfig = field(default_factory=ProbeConfig)
    commit: CommitConfig = field(default_factory=CommitConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)
    atlas: AtlasConfig = field(default_factory=AtlasConfig)
    obsidian: ObsidianConfig = field(default_factory=ObsidianConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    
    @classmethod
    def from_file(cls, path: str) -> 'Config':
        """Load configuration from YAML or JSON file."""
        path = Path(path)
        
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        
        with open(path, 'r') as f:
            if path.suffix in ['.yaml', '.yml']:
                data = yaml.safe_load(f)
            elif path.suffix == '.json':
                data = json.load(f)
            else:
                raise ValueError(f"Unsupported config format: {path.suffix}")
        
        return cls.from_dict(data)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Config':
        """Construct Config from dictionary with nested dataclasses."""
        if not isinstance(data, dict):
            raise TypeError(f"Config.from_dict: expected dict, got {type(data).__name__}")

        # Warn on unknown top-level keys
        known_sections = {f.name for f in fields(cls)}
        unknown = set(data.keys()) - known_sections
        if unknown:
            log.warning("[checkpoint] Config.from_dict: unknown top-level keys ignored: %s", unknown)

        config = cls()

        _section_classes = {
            'project': ProjectConfig, 'paths': PathsConfig, 'render': RenderConfig,
            'mandelbrot': MandelbrotConfig, 'schedule': ScheduleConfig,
            'palette': PaletteConfig, 'probe': ProbeConfig, 'commit': CommitConfig,
            'metrics': MetricsConfig, 'atlas': AtlasConfig, 'obsidian': ObsidianConfig,
            'safety': SafetyConfig,
        }
        for section, klass in _section_classes.items():
            if section in data:
                section_data = data[section]
                if not isinstance(section_data, dict):
                    raise TypeError(f"Config section '{section}' must be a dict, got {type(section_data).__name__}")
                # Warn on unknown keys within section
                valid_keys = {f.name for f in fields(klass)}
                bad = set(section_data.keys()) - valid_keys
                if bad:
                    log.warning("[checkpoint] Config.from_dict: section '%s' has unknown keys: %s (valid: %s)",
                                section, bad, valid_keys)
                # Filter to only valid keys to prevent TypeError on unknown kwargs
                filtered = {k: v for k, v in section_data.items() if k in valid_keys}
                setattr(config, section, klass(**filtered))

        log.info("[checkpoint] Config loaded: %d sections parsed", len([s for s in _section_classes if s in data]))
        return config
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'project': asdict(self.project),
            'paths': asdict(self.paths),
            'render': asdict(self.render),
            'mandelbrot': asdict(self.mandelbrot),
            'schedule': asdict(self.schedule),
            'palette': asdict(self.palette),
            'probe': asdict(self.probe),
            'commit': asdict(self.commit),
            'metrics': asdict(self.metrics),
            'atlas': asdict(self.atlas),
            'obsidian': asdict(self.obsidian),
            'safety': asdict(self.safety),
        }
    
    def validate_for_commit(self):
        """Run all validation checks before expensive commit render."""
        log.info("[checkpoint] validate_for_commit start")
        errors = []

        # Type-check critical numeric fields
        for path, val, expected in [
            ("render.fps", self.render.fps, int),
            ("render.duration_sec", self.render.duration_sec, int),
            ("render.width", self.render.width, int),
            ("render.height", self.render.height, int),
            ("schedule.iter_base", self.schedule.iter_base, int),
            ("schedule.max_iter_cap", self.schedule.max_iter_cap, int),
            ("mandelbrot.center_re", self.mandelbrot.center_re, (int, float)),
            ("mandelbrot.center_im", self.mandelbrot.center_im, (int, float)),
            ("mandelbrot.start_half_width", self.mandelbrot.start_half_width, (int, float)),
            ("mandelbrot.end_half_width", self.mandelbrot.end_half_width, (int, float)),
        ]:
            if not isinstance(val, expected):
                errors.append(f"{path} must be {expected}, got {type(val).__name__}: {val!r}")
        
        # Validate render dimensions
        try:
            if self.safety.require_macroblock_compat:
                self.render.validate_commit()
        except ValueError as e:
            errors.append(str(e))
        
        # Validate frame count will be exact
        expected_frames = self.render.fps * self.render.duration_sec
        if expected_frames <= 0:
            errors.append(
                f"Invalid duration: fps={self.render.fps} * duration_sec={self.render.duration_sec} = {expected_frames}"
            )
        
        # Validate max_iter doesn't explode
        if self.schedule.max_iter_cap <= 0:
            errors.append(f"max_iter_cap must be positive, got {self.schedule.max_iter_cap}")
        
        if errors:
            for error in errors:
                log.error("[checkpoint] commit validation error: %s", error)
            print("COMMIT VALIDATION FAILED:", file=sys.stderr)
            for error in errors:
                print(f"  ❌ {error}", file=sys.stderr)
            raise ValueError(f"Commit validation failed with {len(errors)} error(s)")
        
        log.info("[checkpoint] validate_for_commit passed")
        print("✓ Commit validation passed")


def load_config(path: Optional[str] = None) -> Config:
    """Load configuration from file or return defaults."""
    if path is None:
        log.info("[checkpoint] load_config: no path given, using defaults")
        return Config()
    log.info("[checkpoint] load_config: loading from %s", path)
    config = Config.from_file(path)
    if not isinstance(config, Config):
        raise TypeError(f"[BUG] load_config did not return Config, got {type(config).__name__}")
    return config
