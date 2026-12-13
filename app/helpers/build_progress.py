"""Qt-free helpers backing the TensorRT engine-build progress UI.

Everything in this module is pure Python so it can be unit-tested without a
Qt application instance. It is used by ``app.processors.models_processor``
(build-probe orchestration) and ``app.ui.widgets.trt_build_dialog`` (display).
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Sequence
from typing import Optional

# --- Probe failure diagnostics -----------------------------------------------
#
# TensorRT engine compilation runs inside an isolated child process
# (``onnx_probe_runner.py``). When TensorRT or CUDA hits a native crash on
# Windows, the process exits with a raw 32-bit NTSTATUS code (for example
# ``3221225477`` == ``0xC0000005``). Mapping common codes to plain-English
# names and actionable hints makes failure diagnosis immediately clear to users.

WINDOWS_EXIT_CODE_INFO: dict[int, tuple[str, str]] = {
    0xC0000005: (
        "Access Violation",
        "Native TensorRT/CUDA memory crash — commonly triggered by an aggressive "
        "graph fusion or tactic at high optimization levels. Try lowering this "
        "model's Opt Level (e.g. to 1 or 0) or switching precision (e.g. BF16).",
    ),
    0xC0000409: (
        "Stack Buffer Overrun / Fast-Fail",
        "Native TensorRT/CUDA abort during compilation. Try lowering this "
        "model's Opt Level (e.g. to 1 or 0).",
    ),
    0xC00000FD: (
        "Stack Overflow",
        "Native stack overflow during graph optimization. Try lowering this "
        "model's Opt Level.",
    ),
    0xC000041D: (
        "Unhandled User Callback Exception",
        "Native driver/CUDA exception during engine compilation. Try lowering "
        "Opt Level or freeing GPU VRAM before retrying.",
    ),
    0xC0000135: (
        "Missing DLL",
        "A required CUDA or TensorRT runtime DLL could not be loaded by the "
        "build probe process.",
    ),
    0xC000001D: (
        "Illegal Instruction",
        "Unsupported CPU/GPU instruction encountered during compilation.",
    ),
}

_DIAGNOSTIC_ERROR_TOKENS: tuple[str, ...] = (
    "[e:",
    "[f:",
    "error",
    "out of memory",
    "oom",
    "traceback",
    "runtimeerror",
    "assertion failed",
    "cuda error",
    "myelin",
)


def describe_probe_exit_code(exit_code: int) -> str:
    """Translate a probe subprocess exit code into a human-readable diagnosis."""
    code_int = int(exit_code)
    code_u32 = code_int & 0xFFFFFFFF

    if code_u32 in WINDOWS_EXIT_CODE_INFO:
        name, hint = WINDOWS_EXIT_CODE_INFO[code_u32]
        return f"Exit code {code_int} (0x{code_u32:08X} — {name}): {hint}"

    if code_int == 1:
        return (
            "Exit code 1 (ONNX Runtime / Python error during engine build — "
            "check captured log lines below)."
        )

    if code_int < 0 or code_u32 >= 0x80000000:
        return (
            f"Exit code {code_int} (0x{code_u32:08X} — Native crash/signal "
            "inside TensorRT or CUDA). Try lowering Opt Level or freeing VRAM."
        )

    return f"Exit code {code_int} (unexpected probe termination)."


def is_diagnostic_error_line(line: str) -> bool:
    """Return True if a streamed probe log line looks like a real error message."""
    stripped = line.strip()
    if not stripped:
        return False
    lowered = stripped.lower()
    # Skip ordinary ONNX Runtime / TensorRT warnings unless they explicitly say ERROR.
    if "[w:" in lowered and "error" not in lowered and "out of memory" not in lowered:
        return False
    return any(token in lowered for token in _DIAGNOSTIC_ERROR_TOKENS)


def summarize_probe_failure(
    *,
    model_name: str,
    exit_code: int,
    precision: str,
    opt_level: int,
    attempts: int,
    error_lines: Sequence[str] = (),
    timing_cache_cleared: bool = False,
) -> str:
    """Build a clear, actionable failure diagnosis for a failed TensorRT engine build."""
    parts: list[str] = [
        f"{model_name} ({precision.upper()}, opt_level={opt_level}) failed after "
        f"{attempts} attempt(s).",
        describe_probe_exit_code(exit_code),
    ]

    # Append up to 3 unique recent error lines captured from the probe stream.
    unique_errors: list[str] = []
    seen_errors: set[str] = set()
    for raw_line in error_lines:
        clean = str(raw_line).strip()
        if not clean or clean in seen_errors:
            continue
        seen_errors.add(clean)
        unique_errors.append(clean)
    if unique_errors:
        tail = unique_errors[-3:]
        parts.append("Captured probe errors:\n  - " + "\n  - ".join(tail))

    if timing_cache_cleared:
        parts.append(
            "Cleared the shared TensorRT timing cache so your next retry "
            "builds fresh tactic timings."
        )

    return "\n".join(parts)


# --- Build stage detection ---------------------------------------------------
#
# The engine build happens entirely inside ONNX Runtime's TensorRT execution
# provider, so there is no callback API for true percentage progress. What we
# *can* do is watch the log lines the probe process prints and map known
# ONNX Runtime / TensorRT message fragments onto coarse human-readable
# phases. Matching is deliberately defensive (case-insensitive substring with
# several alternative fragments per phase): if a future TensorRT release
# rewords its logs, the dialog simply stays on the previous stage instead of
# breaking.

STAGE_DEFINITIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Reading and parsing the ONNX graph",
        (
            "attempting to load",
            "parsing model",
            "parsing onnx",
            "parse onnx",
            "reading onnx",
            "loading onnx",
            "graph optimization",
            "graph transformer",
        ),
    ),
    (
        "Compiling and optimizing the TensorRT engine",
        (
            "building engine",
            "build engine",
            "building trt engine",
            "engine generation",
            "tactic",
            "autotun",
            "myelin",
            "timing cache",
            "optimization profile",
            "compiling",
        ),
    ),
    (
        "Writing the engine cache to disk",
        (
            "serializing",
            "serialize ",
            "serialized",
            "serialization",
            "writing engine",
            "saving engine",
            "dumping engine",
            "flushed",
        ),
    ),
    (
        "Build complete",
        ("load successful",),
    ),
)


def parse_build_stage(line: str) -> Optional[str]:
    """Return the human-readable stage label for a probe log line.

    Returns ``None`` when the line matches no known build phase. Later stages
    are checked first so that a line matching several phases (e.g. the final
    "Load successful. TRT engine cache built and flushed." mentions both the
    cache and the success) maps to the most advanced one.
    """
    # Mask out "deserializ*" so it cannot match "serializ*" fragments.
    lowered = line.lower().replace("deserializ", "")
    for label, fragments in reversed(STAGE_DEFINITIONS):
        if any(fragment in lowered for fragment in fragments):
            return label
    return None


class StageTracker:
    """Feeds probe log lines through :func:`parse_build_stage`.

    Only ever advances *forward* through :data:`STAGE_DEFINITIONS`, so
    out-of-order or repeated log lines never move the dialog backwards.
    """

    def __init__(self) -> None:
        self._stage_index = -1

    @property
    def current_label(self) -> Optional[str]:
        """Label of the stage currently reached, or None before any match."""
        if self._stage_index < 0:
            return None
        return STAGE_DEFINITIONS[self._stage_index][0]

    def update(self, line: str) -> Optional[str]:
        """Process one log line; return the label when the stage advances."""
        label = parse_build_stage(line)
        if label is None:
            return None
        labels = [definition[0] for definition in STAGE_DEFINITIONS]
        new_index = labels.index(label)
        if new_index > self._stage_index:
            self._stage_index = new_index
            return label
        return None

    def reset(self) -> None:
        """Forget the current stage (e.g. before a retry attempt)."""
        self._stage_index = -1


def format_duration(seconds: float) -> str:
    """Format a duration in seconds as ``m:ss`` (``h:mm:ss`` past one hour)."""
    if (
        not isinstance(seconds, (int, float))
        or isinstance(seconds, bool)
        or not math.isfinite(seconds)
        or seconds <= 0
    ):
        total = 0
    else:
        total = max(0, int(round(seconds)))
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


class BuildTimeStore:
    """Persists per-model TensorRT engine build durations as JSON.

    The progress dialog uses these to show an honest "usually takes about X"
    estimate once a model has been built before. The file lives next to the
    downloaded models (``model_assets/trt_build_times.json``) so it survives
    both app updates and TensorRT cache wipes — the two events that trigger
    rebuilds.
    """

    MAX_SAMPLES_PER_MODEL = 5
    SCHEMA_VERSION = 1

    def __init__(self, path: str) -> None:
        self.path = path
        self._times: dict[str, list[float]] = self._load()

    def _load(self) -> dict[str, list[float]]:
        try:
            with open(self.path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, ValueError):
            # Missing or corrupt file: start fresh rather than breaking loads.
            return {}

        models = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(models, dict):
            return {}

        times: dict[str, list[float]] = {}
        for key, entry in models.items():
            values = entry.get("times") if isinstance(entry, dict) else None
            if not isinstance(values, list):
                continue
            clean = [
                float(value)
                for value in values
                if isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                and value > 0
            ]
            if clean:
                times[str(key)] = clean[-self.MAX_SAMPLES_PER_MODEL :]
        return times

    def expected_seconds(self, model_key: str) -> Optional[float]:
        """Average of the recorded build durations, or None if unknown."""
        times = self._times.get(model_key)
        if not times:
            return None
        return sum(times) / len(times)

    def sample_count(self, model_key: str) -> int:
        """How many build durations are recorded for the model."""
        return len(self._times.get(model_key, ()))

    def record(self, model_key: str, seconds: float) -> None:
        """Record one successful build duration and persist the store."""
        if (
            not isinstance(seconds, (int, float))
            or isinstance(seconds, bool)
            or not math.isfinite(seconds)
            or seconds <= 0
        ):
            return
        times = self._times.setdefault(model_key, [])
        times.append(float(seconds))
        self._times[model_key] = times[-self.MAX_SAMPLES_PER_MODEL :]
        self._save()

    def _save(self) -> None:
        payload = {
            "version": self.SCHEMA_VERSION,
            "models": {key: {"times": times} for key, times in self._times.items()},
        }
        directory = os.path.dirname(self.path)
        try:
            if directory:
                os.makedirs(directory, exist_ok=True)
            # Write-then-replace so a crash mid-write cannot corrupt the store.
            fd, tmp_path = tempfile.mkstemp(
                dir=directory or None,
                prefix=".trt_build_times.",
                suffix=".tmp",
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(payload, handle, indent=2)
                os.replace(tmp_path, self.path)
            except BaseException:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
                raise
        except OSError as exc:
            # A read-only install must never break model loading.
            print(f"[WARN] Could not persist TensorRT build times: {exc}")
