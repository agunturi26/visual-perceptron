"""
Append-only JSONL trajectory logger for agent and human exploration paths.

CRITICAL: Files are NEVER overwritten. Each session appends to the canonical
JSONL file. Every line is a self-contained JSON object so partial writes
are still parseable.

Usage:
    logger = TrajectoryLogger(artifacts_dir, run_id="my_run", source="agent")
    logger.log_step(frame_idx=0, center_re=-0.74, center_im=0.13,
                    half_width=0.02, max_iter=256, metadata={...})
    logger.close()
"""

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

log = logging.getLogger(__name__)

VALID_SOURCES = {"agent", "human", "probe", "replay"}


class TrajectoryLogger:
    """Append-only JSONL writer for exploration trajectories.

    Guarantees:
    - File is opened in append mode ("a") — never truncates.
    - Each line is flushed immediately so a crash never loses more than one step.
    - Session headers bracket the trajectory for run identification.
    """

    def __init__(
        self,
        output_dir: str | Path,
        run_id: str,
        source: str = "agent",
        filename: Optional[str] = None,
    ):
        """
        Args:
            output_dir: Directory for the JSONL file (created if missing).
            run_id: Unique run identifier (embedded in every line).
            source: One of VALID_SOURCES (agent, human, probe, replay).
            filename: Override the default filename. Default is trajectories.jsonl.
        """
        if not isinstance(run_id, str) or not run_id:
            raise ValueError(f"run_id must be a non-empty string, got {run_id!r}")
        if source not in VALID_SOURCES:
            raise ValueError(f"source must be one of {VALID_SOURCES}, got {source!r}")

        self.run_id = run_id
        self.source = source
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._filename = filename or "trajectories.jsonl"
        self._path = self.output_dir / self._filename
        self._step_count = 0
        self._closed = False

        # ── open in APPEND mode — never overwrite ──
        self._fh = open(self._path, "a", encoding="utf-8")

        # ── write session header ──
        header = {
            "_type": "session_start",
            "run_id": self.run_id,
            "source": self.source,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "pid": os.getpid(),
        }
        self._write_line(header)
        log.info(
            "[checkpoint] TrajectoryLogger opened: %s (append, source=%s, run=%s)",
            self._path, self.source, self.run_id,
        )

    def log_step(
        self,
        frame_idx: int,
        center_re: float,
        center_im: float,
        half_width: float,
        max_iter: int,
        metadata: Optional[Dict[str, Any]] = None,
        action: Optional[str] = None,
    ) -> None:
        """Record one exploration step (viewport state + optional metadata).

        Args:
            frame_idx: Frame / step number in the trajectory.
            center_re: Real part of the complex-plane center.
            center_im: Imaginary part of the complex-plane center.
            half_width: Half-width of the viewport.
            max_iter: Iteration count used for this step.
            metadata: Optional dict of per-frame metrics (escaped_ratio, etc.).
            action: Optional label for the action taken (zoom_in, pan_left, …).
        """
        if self._closed:
            raise RuntimeError("TrajectoryLogger is closed; cannot log_step")

        if not isinstance(frame_idx, int):
            raise TypeError(f"frame_idx must be int, got {type(frame_idx).__name__}")
        for name, val in [("center_re", center_re), ("center_im", center_im),
                          ("half_width", half_width)]:
            if not isinstance(val, (int, float)):
                raise TypeError(f"{name} must be numeric, got {type(val).__name__}: {val!r}")
        if not isinstance(max_iter, int):
            raise TypeError(f"max_iter must be int, got {type(max_iter).__name__}")

        record: Dict[str, Any] = {
            "_type": "step",
            "run_id": self.run_id,
            "source": self.source,
            "frame_idx": frame_idx,
            "center_re": center_re,
            "center_im": center_im,
            "half_width": half_width,
            "max_iter": max_iter,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if action is not None:
            record["action"] = str(action)
        if metadata is not None:
            if not isinstance(metadata, dict):
                raise TypeError(f"metadata must be dict, got {type(metadata).__name__}")
            record["metadata"] = metadata

        self._write_line(record)
        self._step_count += 1

    def log_event(self, event_type: str, data: Optional[Dict[str, Any]] = None) -> None:
        """Record an arbitrary event (e.g. trust update, norm change)."""
        if self._closed:
            raise RuntimeError("TrajectoryLogger is closed; cannot log_event")
        record: Dict[str, Any] = {
            "_type": "event",
            "event": str(event_type),
            "run_id": self.run_id,
            "source": self.source,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if data is not None:
            record["data"] = data
        self._write_line(record)

    def close(self) -> None:
        """Write session footer and close the file handle."""
        if self._closed:
            return
        footer = {
            "_type": "session_end",
            "run_id": self.run_id,
            "source": self.source,
            "steps_logged": self._step_count,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self._write_line(footer)
        self._fh.close()
        self._closed = True
        log.info(
            "[checkpoint] TrajectoryLogger closed: %d steps written to %s",
            self._step_count, self._path,
        )

    @property
    def path(self) -> Path:
        """Return the path of the JSONL file."""
        return self._path

    @property
    def step_count(self) -> int:
        return self._step_count

    def _write_line(self, obj: dict) -> None:
        """Serialize one JSON object as a single line and flush immediately."""
        line = json.dumps(obj, separators=(",", ":"), default=str)
        self._fh.write(line + "\n")
        self._fh.flush()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def __del__(self):
        if not self._closed:
            try:
                self.close()
            except Exception:
                pass


def read_trajectory(path: str | Path) -> list[dict]:
    """Parse a JSONL trajectory file and return a list of dicts."""
    records = []
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Trajectory file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        for lineno, raw in enumerate(f, 1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                records.append(json.loads(raw))
            except json.JSONDecodeError as e:
                log.warning("[checkpoint] read_trajectory: malformed line %d in %s: %s", lineno, path, e)
    log.info("[checkpoint] read_trajectory: loaded %d records from %s", len(records), path)
    return records


def filter_steps(records: list[dict], source: Optional[str] = None,
                 run_id: Optional[str] = None) -> list[dict]:
    """Return only 'step' records, optionally filtered by source and/or run_id."""
    out = [r for r in records if r.get("_type") == "step"]
    if source is not None:
        out = [r for r in out if r.get("source") == source]
    if run_id is not None:
        out = [r for r in out if r.get("run_id") == run_id]
    return out