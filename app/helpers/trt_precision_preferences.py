"""Persistent TensorRT build preferences (precision, per-model opt_level, retries).

This module stores the user's global TensorRT settings in a single JSON file
next to the downloaded model assets (``model_assets/trt_precision_preferences.json``)
so that preferences survive clean workspaces, workspace switches, and cache wipes:

1. **Per-model precision** (``"fp16"``, ``"bf16"``, or ``"fp32"``):
   - ``fp16_safe_models_list`` and ``bf16_safe_models_list`` in
     ``app.processors.models_data`` are the authoritative cross-GPU whitelists.
   - Models NOT on ``fp16_safe_models_list`` cannot be set to ``"fp16"``;
     models NOT on ``bf16_safe_models_list`` cannot be set to ``"bf16"``;
     models on NEITHER whitelist are strictly locked to ``"fp32"``.
   - Models in ``fp16_safe_models_list`` (excluding ``fp16_mild_drift_models``)
     default to ``"fp16"``. Models where FP16 is unsafe/excluded but BF16 is
     clean and faster (in ``bf16_safe_models_list`` and not in
     ``bf16_mild_drift_models``) default to ``"bf16"`` on Ampere+ (sm_80+)
     GPUs and fall back to ``"fp32"`` on older GPUs. Mild-drift and strict-FP32
     models always default to ``"fp32"``.
2. **Per-model TensorRT builder optimization level** (``0``–``5``, default ``5``):
   - Remembered per model until changed so new builds and rebuilds honor the
     user's chosen level (e.g. ``1`` or ``0`` for StyleGAN2 FP32 restorers on
     Blackwell) without automatic step-down.
3. **Global probe retry count** (``1``–``10``, default ``3``):
   - Controls how many probe attempts ``ModelsProcessor.load_model()`` performs
     for a model before reporting failure. After each failed attempt, the
     model's partial cache and the shared timing cache are cleared so the next
     retry measures fresh tactic timings.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from collections.abc import Iterable, Mapping
from typing import Final

from app.processors.models_data import (
    bf16_mild_drift_models,
    bf16_safe_models_list,
    fp16_mild_drift_models,
    fp16_safe_models_list,
    models_dir,
)

PRECISION_FP16: Final[str] = "fp16"
PRECISION_BF16: Final[str] = "bf16"
PRECISION_FP32: Final[str] = "fp32"
VALID_PRECISIONS: Final[frozenset[str]] = frozenset(
    {PRECISION_FP16, PRECISION_BF16, PRECISION_FP32}
)

DEFAULT_TRT_OPT_LEVEL: Final[int] = 5
MIN_TRT_OPT_LEVEL: Final[int] = 0
MAX_TRT_OPT_LEVEL: Final[int] = 5
VALID_TRT_OPT_LEVELS: Final[tuple[int, ...]] = (0, 1, 2, 3, 4, 5)

DEFAULT_PROBE_MAX_RETRIES: Final[int] = 3
MIN_PROBE_MAX_RETRIES: Final[int] = 1
MAX_PROBE_MAX_RETRIES: Final[int] = 10

DEFAULT_PREFERENCES_FILENAME: Final[str] = "trt_precision_preferences.json"
DEFAULT_PREFERENCES_PATH: Final[str] = os.path.join(
    str(models_dir), DEFAULT_PREFERENCES_FILENAME
)


def is_model_fp16_whitelisted(model_name: str) -> bool:
    """Return True if ``model_name`` is eligible for FP16 acceleration."""
    return model_name in fp16_safe_models_list


def is_model_bf16_whitelisted(model_name: str) -> bool:
    """Return True if ``model_name`` is eligible for BF16 acceleration (sm_80+)."""
    return model_name in bf16_safe_models_list


def is_model_strict_fp32(model_name: str, *, bf16_supported: bool = True) -> bool:
    """Return True if ``model_name`` is strictly locked to FP32 on this GPU."""
    return not is_model_fp16_whitelisted(model_name) and not (
        bf16_supported and is_model_bf16_whitelisted(model_name)
    )


def get_allowed_precisions(
    model_name: str, *, bf16_supported: bool = True
) -> tuple[str, ...]:
    """Return the ordered tuple of permitted TensorRT precisions for ``model_name``."""
    allowed: list[str] = []
    if is_model_fp16_whitelisted(model_name):
        allowed.append(PRECISION_FP16)
    if bf16_supported and is_model_bf16_whitelisted(model_name):
        allowed.append(PRECISION_BF16)
    allowed.append(PRECISION_FP32)
    return tuple(allowed)


def normalize_precision(precision: str) -> str:
    """Normalize a user-provided precision string to ``'fp16'``, ``'bf16'``, or ``'fp32'``."""
    cleaned = str(precision).strip().lower()
    if cleaned not in VALID_PRECISIONS:
        raise ValueError(
            f"Unsupported TensorRT precision '{precision}'. "
            f"Expected one of {sorted(VALID_PRECISIONS)}."
        )
    return cleaned


def normalize_opt_level(opt_level: int) -> int:
    """Validate and normalize a TensorRT builder optimization level (0..5)."""
    if isinstance(opt_level, bool):
        raise ValueError(
            f"Optimization level must be an integer 0..5, got {opt_level!r}."
        )
    try:
        level = int(opt_level)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Optimization level must be an integer 0..5, got {opt_level!r}."
        ) from exc
    if level < MIN_TRT_OPT_LEVEL or level > MAX_TRT_OPT_LEVEL:
        raise ValueError(
            f"TensorRT optimization level must be between {MIN_TRT_OPT_LEVEL} "
            f"and {MAX_TRT_OPT_LEVEL}, got {level}."
        )
    return level


def normalize_retry_count(retries: int) -> int:
    """Validate and normalize the per-model TensorRT probe retry count (1..10)."""
    if isinstance(retries, bool):
        raise ValueError(f"Retry count must be an integer 1..10, got {retries!r}.")
    try:
        count = int(retries)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Retry count must be an integer 1..10, got {retries!r}."
        ) from exc
    if count < MIN_PROBE_MAX_RETRIES or count > MAX_PROBE_MAX_RETRIES:
        raise ValueError(
            f"Probe retry count must be between {MIN_PROBE_MAX_RETRIES} "
            f"and {MAX_PROBE_MAX_RETRIES}, got {count}."
        )
    return count


class TrtPrecisionPreferences:
    """Thread-safe persistent store for TensorRT precision, opt_level, and retry settings.

    Only non-default overrides are persisted for per-model precisions and
    optimization levels, while explicit entries matching defaults are accepted
    cleanly on load. Backwards-compatible with v1 JSON files.
    """

    SCHEMA_VERSION: Final[int] = 2

    def __init__(self, file_path: str | None = None) -> None:
        self.file_path: str = file_path or DEFAULT_PREFERENCES_PATH
        self._lock = threading.RLock()
        self._overrides: dict[str, str] = {}
        self._opt_level_overrides: dict[str, int] = {}
        self._probe_max_retries: int = DEFAULT_PROBE_MAX_RETRIES
        self._load_state_from_disk()

    # ------------------------------------------------------------------
    # Precision query helpers
    # ------------------------------------------------------------------

    @staticmethod
    def is_model_fp16_whitelisted(model_name: str) -> bool:
        """Return True if ``model_name`` is on the FP16-safe whitelist."""
        return is_model_fp16_whitelisted(model_name)

    @staticmethod
    def is_model_bf16_whitelisted(model_name: str) -> bool:
        """Return True if ``model_name`` is on the BF16-safe whitelist."""
        return is_model_bf16_whitelisted(model_name)

    @staticmethod
    def is_model_strict_fp32(model_name: str, *, bf16_supported: bool = True) -> bool:
        """Return True if ``model_name`` is strictly locked to FP32."""
        return is_model_strict_fp32(model_name, bf16_supported=bf16_supported)

    @staticmethod
    def get_allowed_precisions(
        model_name: str, *, bf16_supported: bool = True
    ) -> tuple[str, ...]:
        """Return permitted TensorRT precisions for ``model_name``."""
        return get_allowed_precisions(model_name, bf16_supported=bf16_supported)

    @staticmethod
    def get_default_precision(model_name: str, *, bf16_supported: bool = True) -> str:
        """Return the default precision for ``model_name``.

        - Clean & faster FP16-whitelisted models (not mild-drift) default to FP16.
        - Clean & faster BF16-whitelisted models where FP16 is unavailable/excluded
          default to BF16 on Ampere+ (sm_80+) GPUs, or FP32 on older GPUs.
        - Mild-drift models and strict-FP32 models always default to FP32.
        """
        if (
            is_model_fp16_whitelisted(model_name)
            and model_name not in fp16_mild_drift_models
        ):
            return PRECISION_FP16
        if (
            bf16_supported
            and is_model_bf16_whitelisted(model_name)
            and model_name not in bf16_mild_drift_models
        ):
            return PRECISION_BF16
        return PRECISION_FP32

    def get_model_precision(
        self, model_name: str, *, bf16_supported: bool = True
    ) -> str:
        """Return the effective TensorRT precision (``'fp16'``, ``'bf16'``, or ``'fp32'``).

        Enforces both ``fp16_safe_models_list`` and ``bf16_safe_models_list``:
        stale or disallowed entries on disk are safely ignored, and models on
        neither whitelist always resolve to ``'fp32'``.
        """
        with self._lock:
            saved = self._overrides.get(model_name)
            if saved == PRECISION_FP32:
                return PRECISION_FP32
            if (
                saved == PRECISION_BF16
                and bf16_supported
                and is_model_bf16_whitelisted(model_name)
            ):
                return PRECISION_BF16
            if saved == PRECISION_FP16 and is_model_fp16_whitelisted(model_name):
                return PRECISION_FP16
            return self.get_default_precision(model_name, bf16_supported=bf16_supported)

    def is_fp16_enabled(self, model_name: str) -> bool:
        """Return True when ``model_name`` should build and run in FP16."""
        return self.get_model_precision(model_name) == PRECISION_FP16

    def is_bf16_enabled(self, model_name: str) -> bool:
        """Return True when ``model_name`` should build and run in BF16."""
        return self.get_model_precision(model_name) == PRECISION_BF16

    def get_all_precisions(self, model_names: Iterable[str]) -> dict[str, str]:
        """Return a mapping of ``{model_name: effective_precision}``."""
        with self._lock:
            return {name: self.get_model_precision(name) for name in model_names}

    # ------------------------------------------------------------------
    # Per-model optimization level helpers
    # ------------------------------------------------------------------

    def get_model_opt_level(self, model_name: str) -> int:
        """Return the saved TensorRT builder optimization level (0..5) for ``model_name``."""
        with self._lock:
            return self._opt_level_overrides.get(model_name, DEFAULT_TRT_OPT_LEVEL)

    def get_all_opt_levels(self, model_names: Iterable[str]) -> dict[str, int]:
        """Return a mapping of ``{model_name: effective_opt_level}``."""
        with self._lock:
            return {name: self.get_model_opt_level(name) for name in model_names}

    def set_model_opt_level(
        self,
        model_name: str,
        opt_level: int,
        *,
        save: bool = True,
    ) -> bool:
        """Persist the manual TensorRT optimization level for ``model_name``.

        Returns:
            True if the effective optimization level changed, False otherwise.
        """
        normalized_level = normalize_opt_level(opt_level)
        with self._lock:
            previous_level = self.get_model_opt_level(model_name)
            if normalized_level == DEFAULT_TRT_OPT_LEVEL:
                self._opt_level_overrides.pop(model_name, None)
            else:
                self._opt_level_overrides[model_name] = normalized_level
            changed = normalized_level != previous_level
            if save:
                self._save_to_disk()
            return changed

    def set_opt_levels_batch(self, updates: Mapping[str, int]) -> list[str]:
        """Apply multiple per-model optimization level updates in one atomic write.

        Returns:
            List of model names whose optimization level actually changed.
        """
        changed_models: list[str] = []
        with self._lock:
            for model_name, opt_level in updates.items():
                if self.set_model_opt_level(model_name, opt_level, save=False):
                    changed_models.append(model_name)
            self._save_to_disk()
        return changed_models

    def reset_all_opt_levels(self) -> list[str]:
        """Reset every model's optimization level back to ``DEFAULT_TRT_OPT_LEVEL`` (5)."""
        changed_models: list[str] = []
        with self._lock:
            for model_name in list(self._opt_level_overrides.keys()):
                if self._opt_level_overrides.pop(model_name) != DEFAULT_TRT_OPT_LEVEL:
                    changed_models.append(model_name)
            self._save_to_disk()
        return changed_models

    # ------------------------------------------------------------------
    # Global probe retry count helpers
    # ------------------------------------------------------------------

    def get_probe_max_retries(self) -> int:
        """Return the configured number of TensorRT build probe attempts per model."""
        with self._lock:
            return self._probe_max_retries

    def set_probe_max_retries(self, retries: int, *, save: bool = True) -> bool:
        """Set and persist the number of TensorRT build probe attempts per model (1..10)."""
        normalized_retries = normalize_retry_count(retries)
        with self._lock:
            changed = normalized_retries != self._probe_max_retries
            self._probe_max_retries = normalized_retries
            if save:
                self._save_to_disk()
            return changed

    # ------------------------------------------------------------------
    # Precision mutation helpers
    # ------------------------------------------------------------------

    def set_model_precision(
        self,
        model_name: str,
        precision: str,
        *,
        save: bool = True,
    ) -> bool:
        """Update a single model's precision preference.

        ``'fp16'`` is only permitted for models in ``fp16_safe_models_list`` and
        ``'bf16'`` is only permitted for models in ``bf16_safe_models_list``
        (disallowed requests are clamped to ``'fp32'``). Models in neither
        whitelist are strictly locked to ``'fp32'``.

        Returns:
            True if the model's effective precision changed, False otherwise.
        """
        normalized = normalize_precision(precision)
        if normalized == PRECISION_FP16 and not is_model_fp16_whitelisted(model_name):
            effective_target = PRECISION_FP32
        elif normalized == PRECISION_BF16 and not is_model_bf16_whitelisted(model_name):
            effective_target = PRECISION_FP32
        else:
            effective_target = normalized

        with self._lock:
            previous_effective = self.get_model_precision(model_name)
            default_precision = self.get_default_precision(model_name)

            if effective_target == default_precision:
                self._overrides.pop(model_name, None)
            else:
                self._overrides[model_name] = effective_target

            changed = effective_target != previous_effective
            if save:
                self._save_to_disk()
            return changed

    def set_precisions_batch(self, updates: Mapping[str, str]) -> list[str]:
        """Apply multiple precision updates in a single atomic disk write.

        Returns:
            List of model names whose effective precision actually changed.
        """
        changed_models: list[str] = []
        with self._lock:
            for model_name, precision in updates.items():
                if self.set_model_precision(model_name, precision, save=False):
                    changed_models.append(model_name)
            self._save_to_disk()
        return changed_models

    def reset_to_whitelist_defaults(self) -> list[str]:
        """Reset all models to the whitelist default (whitelisted = FP16, others = FP32).

        Returns:
            List of model names whose effective precision changed.
        """
        changed_models: list[str] = []
        with self._lock:
            for model_name in list(self._overrides.keys()):
                before = self.get_model_precision(model_name)
                self._overrides.pop(model_name, None)
                after = self.get_model_precision(model_name)
                if before != after:
                    changed_models.append(model_name)
            self._save_to_disk()
        return changed_models

    def set_all_to_fp32(self, model_names: Iterable[str] | None = None) -> list[str]:
        """Force all models (or the given subset) to FP32.

        Clears any FP16/BF16 defaults and overrides cleanly.
        """
        if model_names is None:
            with self._lock:
                target_names = list(
                    dict.fromkeys(
                        list(fp16_safe_models_list)
                        + list(bf16_safe_models_list)
                        + list(self._overrides.keys())
                    )
                )
        else:
            target_names = list(model_names)
        updates = {name: PRECISION_FP32 for name in target_names}
        return self.set_precisions_batch(updates)

    def set_all_to_bf16(self, model_names: Iterable[str] | None = None) -> list[str]:
        """Switch all BF16-whitelisted models (or the given subset) to BF16.

        Models not on ``bf16_safe_models_list`` remain clamped to FP32.
        """
        if model_names is None:
            target_names = list(bf16_safe_models_list)
        else:
            target_names = list(model_names)
        updates = {name: PRECISION_BF16 for name in target_names}
        return self.set_precisions_batch(updates)

    def reload(self) -> None:
        """Reload all preferences from disk, replacing in-memory state."""
        with self._lock:
            self._load_state_from_disk()

    # ------------------------------------------------------------------
    # Disk persistence (crash-safe atomic write)
    # ------------------------------------------------------------------

    def _load_state_from_disk(self) -> None:
        """Read and validate the JSON preferences file; fall back to defaults on error."""
        self._overrides = {}
        self._opt_level_overrides = {}
        self._probe_max_retries = DEFAULT_PROBE_MAX_RETRIES

        try:
            with open(self.file_path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, ValueError):
            return

        if not isinstance(payload, dict):
            return

        # 1. Per-model precisions
        raw_precisions = payload.get("model_precisions")
        if isinstance(raw_precisions, dict):
            cleaned_precisions: dict[str, str] = {}
            for raw_name, raw_precision in raw_precisions.items():
                model_name = str(raw_name)
                precision_str = str(raw_precision).strip().lower()
                if precision_str not in VALID_PRECISIONS:
                    continue
                if precision_str == PRECISION_FP16 and not is_model_fp16_whitelisted(
                    model_name
                ):
                    # Ignore any stale/unsafe FP16 entry for a non-whitelisted model.
                    continue
                if precision_str == PRECISION_BF16 and not is_model_bf16_whitelisted(
                    model_name
                ):
                    # Ignore any stale/unsafe BF16 entry for a non-whitelisted model.
                    continue
                if precision_str != self.get_default_precision(model_name):
                    cleaned_precisions[model_name] = precision_str
            self._overrides = cleaned_precisions

        # 2. Per-model optimization levels (0..5)
        raw_opt_levels = payload.get("model_opt_levels")
        if isinstance(raw_opt_levels, dict):
            cleaned_opt_levels: dict[str, int] = {}
            for raw_name, raw_level in raw_opt_levels.items():
                try:
                    level = normalize_opt_level(raw_level)
                except ValueError:
                    continue
                if level != DEFAULT_TRT_OPT_LEVEL:
                    cleaned_opt_levels[str(raw_name)] = level
            self._opt_level_overrides = cleaned_opt_levels

        # 3. Global probe retry count (1..10)
        if "probe_max_retries" in payload:
            try:
                self._probe_max_retries = normalize_retry_count(
                    payload["probe_max_retries"]
                )
            except ValueError:
                self._probe_max_retries = DEFAULT_PROBE_MAX_RETRIES

    def _save_to_disk(self) -> None:
        """Persist preferences atomically via temporary file + ``os.replace``."""
        payload = {
            "version": self.SCHEMA_VERSION,
            "model_precisions": dict(sorted(self._overrides.items())),
            "model_opt_levels": dict(sorted(self._opt_level_overrides.items())),
            "probe_max_retries": self._probe_max_retries,
        }
        directory = os.path.dirname(self.file_path)
        try:
            if directory:
                os.makedirs(directory, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(
                dir=directory or None,
                prefix=".trt_precision_preferences.",
                suffix=".tmp",
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(payload, handle, indent=2)
                os.replace(tmp_path, self.path_for_replace())
            except BaseException:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
                raise
        except OSError as exc:
            print(f"[WARN] Could not persist TensorRT build preferences: {exc}")

    def path_for_replace(self) -> str:
        return self.file_path
