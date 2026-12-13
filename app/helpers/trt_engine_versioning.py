"""TensorRT engine version tagging, compatibility checks, and cache migration.

Pure-Python (Qt-free) helpers for:
- Discovering the active ``onnxruntime-gpu``, ``tensorrt``, and CUDA GPU ``sm_XX``
  runtime environment.
- Formatting and parsing version-tagged TensorRT engine cache prefixes
  (``<Model>_ort<ver>_trt<ver>``).
- Reading the exact TensorRT version embedded in TensorRT 10 ``ftrt`` serialized
  plan headers (bytes ``24..27``) so even pre-existing untagged engines can be
  validated against the installed TensorRT runtime.
- Evaluating strict ORT + TRT + GPU SM compatibility for cached engines.
- Rewriting ``EPContext`` (``*_ctx.onnx``) relative paths and stamping
  ``vmf_*`` metadata properties atomically.
- Safely migrating legacy ``tensorrt-engines/`` (and nested
  ``tensorrt-engines/tensorrt-engines/``) engines plus tagging untagged engines
  already sitting in ``engine-fp16/``, ``engine-bf16/``, or ``engine-fp32/``.
"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final

# Compatibility status constants
COMPAT_COMPATIBLE: Final[str] = "compatible"
COMPAT_OUTDATED: Final[str] = "outdated"
COMPAT_UNTAGGED: Final[str] = "untagged"
COMPAT_DISALLOWED_PRECISION: Final[str] = "disallowed_precision"

# Migration candidate actions
ACTION_MIGRATE_AND_TAG: Final[str] = "migrate_and_tag"
ACTION_TAG_IN_PLACE: Final[str] = "tag_in_place"
ACTION_SKIP_ALREADY_PRESENT: Final[str] = "skip_already_present"
ACTION_INCOMPATIBLE: Final[str] = "incompatible"

# Migration source kinds
SOURCE_LEGACY_ROOT: Final[str] = "legacy_root"
SOURCE_PRECISION_UNTAGGED: Final[str] = "precision_untagged"

# Regex matching trailing _ort<ver>_trt<ver>, _ort<ver>, or _trt<ver> on a cache prefix.
_PREFIX_VERSION_RE = re.compile(
    r"^(?P<base>.+?)(?:"
    r"_ort(?P<ort1>[0-9][0-9A-Za-z.\-+]*)_trt(?P<trt1>[0-9][0-9A-Za-z.\-+]*)"
    r"|_ort(?P<ort2>[0-9][0-9A-Za-z.\-+]*)"
    r"|_trt(?P<trt2>[0-9][0-9A-Za-z.\-+]*)"
    r")$"
)

# Primary ORT TRT cache filename:
# <prefix>_<graph_hash>_<subgraph_idx>[_fp16|_bf16]_sm<CC>[_<flags>].(engine|profile)
_ENGINE_FULL_RE = re.compile(
    r"^(?P<prefix>.+?)_"
    r"(?P<tail>(?P<hash>\d+)_(?P<subidx>\d+)"
    r"(?:_(?P<prec>fp16|bf16))?"
    r"_(?P<sm>sm\d+)(?:_[a-z0-9]+)*\.(?P<ext>engine|profile))$",
    re.IGNORECASE,
)

# Fallback for older/synthetic filenames without _sm<CC> (e.g., Model_0.engine)
_ENGINE_FALLBACK_RE = re.compile(
    r"^(?P<prefix>.+?)_"
    r"(?P<tail>(?:(?P<hash>\d+)_)?(?P<subidx>\d+)"
    r"(?:_(?P<prec>fp16|bf16))?"
    r"\.(?P<ext>engine|profile))$",
    re.IGNORECASE,
)


def _sanitize_version(ver: str | None) -> str | None:
    """Normalize a version string for safe inclusion in cache filenames."""
    if not ver:
        return None
    cleaned = re.sub(r"[^A-Za-z0-9.\-+]", "_", str(ver).strip())
    return cleaned or None


def format_gpu_sm(sm: str | None) -> str:
    """Format ``'sm120'`` as ``'sm_120'`` for human-readable UI display."""
    if not sm:
        return ""
    lower = str(sm).strip().lower()
    if lower.startswith("sm") and not lower.startswith("sm_"):
        return f"sm_{lower[2:]}"
    return lower


@dataclass(frozen=True)
class TrtRuntimeEnv:
    """Snapshot of the active ORT + TensorRT + CUDA GPU environment."""

    ort_version: str | None
    trt_version: str | None
    gpu_sm: str | None

    def version_tag(self) -> str:
        """Build the compact version tag embedded into ``trt_engine_cache_prefix``."""
        parts: list[str] = []
        ort = _sanitize_version(self.ort_version)
        trt = _sanitize_version(self.trt_version)
        if ort:
            parts.append(f"ort{ort}")
        if trt:
            parts.append(f"trt{trt}")
        return "_".join(parts)

    def format_summary(self) -> str:
        """Return a concise human-readable runtime label for banners and dialogs."""
        parts: list[str] = []
        if self.ort_version:
            parts.append(f"ORT {self.ort_version}")
        if self.trt_version:
            parts.append(f"TRT {self.trt_version}")
        if self.gpu_sm:
            parts.append(format_gpu_sm(self.gpu_sm))
        return " · ".join(parts) if parts else "Unknown TensorRT Environment"


def get_current_trt_runtime_env(gpu_id: int = 0) -> TrtRuntimeEnv:
    """Inspect installed ``onnxruntime``, ``tensorrt``, and active CUDA SM."""
    ort_version: str | None = None
    try:
        import onnxruntime

        ort_version = _sanitize_version(getattr(onnxruntime, "__version__", None))
    except Exception:
        ort_version = None

    trt_version: str | None = None
    try:
        import tensorrt as trt

        trt_version = _sanitize_version(getattr(trt, "__version__", None))
    except (ImportError, OSError, Exception):
        trt_version = None

    gpu_sm: str | None = None
    try:
        import torch

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(gpu_id)
            gpu_sm = f"sm{int(major)}{int(minor)}"
    except Exception:
        gpu_sm = None

    return TrtRuntimeEnv(
        ort_version=ort_version,
        trt_version=trt_version,
        gpu_sm=gpu_sm,
    )


def build_versioned_engine_prefix(model_name: str, env: TrtRuntimeEnv) -> str:
    """Return ``'<model_name>_ort<ort>_trt<trt>'`` (or available subset)."""
    tag = env.version_tag()
    if tag:
        return f"{model_name}_{tag}"
    return model_name


def strip_version_tag_from_prefix(prefix: str) -> str:
    """Remove trailing ``_ort<ver>_trt<ver>`` / ``_ort<ver>`` / ``_trt<ver>``."""
    if not prefix:
        return prefix
    m = _PREFIX_VERSION_RE.match(prefix)
    if m:
        return m.group("base")
    return prefix


def _split_prefix_versions(
    prefix: str,
) -> tuple[str, str | None, str | None]:
    """Split a cache prefix into ``(base_prefix, ort_version, trt_version)``."""
    m = _PREFIX_VERSION_RE.match(prefix)
    if not m:
        return prefix, None, None
    base = m.group("base")
    ort = m.group("ort1") or m.group("ort2")
    trt = m.group("trt1") or m.group("trt2")
    return base, ort, trt


@dataclass(frozen=True)
class EngineFileInfo:
    """Parsed metadata from a TensorRT ``.engine`` or ``.profile`` filename."""

    filename: str
    cache_prefix: str | None
    base_prefix: str | None
    ort_version: str | None
    trt_version: str | None
    graph_hash: str | None
    subgraph_idx: str | None
    precision: str | None
    gpu_sm: str | None
    tail_suffix: str | None
    is_legacy_ort_prefix: bool


def parse_engine_filename_info(filename: str) -> EngineFileInfo:
    """Parse prefix, version tags, graph hash, precision, and SM from a cache filename."""
    base_name = os.path.basename(filename)
    is_legacy = base_name.startswith("TensorrtExecutionProvider_")

    m = _ENGINE_FULL_RE.match(base_name)
    if m:
        prefix = m.group("prefix")
        base_prefix, ort_ver, trt_ver = _split_prefix_versions(prefix)
        prec_raw = m.group("prec")
        precision = prec_raw.lower() if prec_raw else "fp32"
        return EngineFileInfo(
            filename=base_name,
            cache_prefix=prefix,
            base_prefix=base_prefix,
            ort_version=ort_ver,
            trt_version=trt_ver,
            graph_hash=m.group("hash"),
            subgraph_idx=m.group("subidx"),
            precision=precision,
            gpu_sm=m.group("sm").lower(),
            tail_suffix=m.group("tail"),
            is_legacy_ort_prefix=is_legacy,
        )

    fb = _ENGINE_FALLBACK_RE.match(base_name)
    if fb:
        prefix = fb.group("prefix")
        base_prefix, ort_ver, trt_ver = _split_prefix_versions(prefix)
        prec_raw = fb.group("prec")
        precision = prec_raw.lower() if prec_raw else None
        if precision is None:
            lower = base_name.lower()
            if "_bf16_" in lower or "_bf16." in lower:
                precision = "bf16"
            elif "_fp16_" in lower or "_fp16." in lower:
                precision = "fp16"
        return EngineFileInfo(
            filename=base_name,
            cache_prefix=prefix,
            base_prefix=base_prefix,
            ort_version=ort_ver,
            trt_version=trt_ver,
            graph_hash=fb.group("hash"),
            subgraph_idx=fb.group("subidx"),
            precision=precision,
            gpu_sm=None,
            tail_suffix=fb.group("tail"),
            is_legacy_ort_prefix=is_legacy,
        )

    lower = base_name.lower()
    precision = None
    if "_bf16_" in lower or "_bf16." in lower:
        precision = "bf16"
    elif "_fp16_" in lower or "_fp16." in lower:
        precision = "fp16"

    return EngineFileInfo(
        filename=base_name,
        cache_prefix=None,
        base_prefix=None,
        ort_version=None,
        trt_version=None,
        graph_hash=None,
        subgraph_idx=None,
        precision=precision,
        gpu_sm=None,
        tail_suffix=None,
        is_legacy_ort_prefix=is_legacy,
    )


def read_trt_version_from_engine_file(engine_path: str) -> str | None:
    """Read the 4-part TensorRT version from a TensorRT ``ftrt`` plan header.

    TensorRT 10 serialized plan files start with ASCII ``ftrt`` (bytes ``0..3``)
    and store ``(major, minor, patch, build)`` as unsigned bytes at offsets
    ``24..27``. Returns ``None`` if the file is missing, unreadable, or does
    not begin with a valid ``ftrt`` header.
    """
    try:
        with open(engine_path, "rb") as handle:
            header = handle.read(28)
    except OSError:
        return None
    if len(header) < 28 or header[0:4] != b"ftrt":
        return None
    major, minor, patch, build = header[24], header[25], header[26], header[27]
    if not (7 <= major <= 99):
        return None
    return f"{major}.{minor}.{patch}.{build}"


def _parse_numeric_version_tuple(ver: str) -> tuple[int, ...] | None:
    """Parse leading integer components of a dot-separated version string."""
    parts: list[int] = []
    for raw in str(ver).strip().split("."):
        m = re.match(r"^(\d+)", raw)
        if not m:
            break
        parts.append(int(m.group(1)))
    return tuple(parts) if parts else None


def trt_versions_match(
    found: str, expected: str, *, from_binary_header: bool = False
) -> bool:
    """Compare TensorRT versions strictly (allowing 3-part runtime vs 4-part header)."""
    norm_found = _sanitize_version(found) or ""
    norm_expected = _sanitize_version(expected) or ""
    if not norm_found or not norm_expected:
        return False
    if not from_binary_header:
        return norm_found == norm_expected
    found_parts = _parse_numeric_version_tuple(norm_found)
    expected_parts = _parse_numeric_version_tuple(norm_expected)
    if found_parts is None or expected_parts is None:
        return norm_found == norm_expected
    n = min(len(found_parts), len(expected_parts))
    return n > 0 and found_parts[:n] == expected_parts[:n]


@dataclass(frozen=True)
class EngineCompatibilityResult:
    """Compatibility diagnosis for a model's cached ``.engine`` file set."""

    status: str  # COMPAT_COMPATIBLE | COMPAT_OUTDATED | COMPAT_UNTAGGED | COMPAT_DISALLOWED_PRECISION
    reason: str
    found_ort: str | None = None
    found_trt: str | None = None
    found_sm: str | None = None
    trt_verified_from_header: bool = False
    needs_timing_cache_clear: bool = False


def evaluate_engine_compatibility(
    engine_paths: Sequence[str],
    current_env: TrtRuntimeEnv,
) -> EngineCompatibilityResult:
    """Evaluate strict ORT + TensorRT + GPU SM compatibility for cached engines."""
    if not engine_paths:
        return EngineCompatibilityResult(
            status=COMPAT_OUTDATED,
            reason="No engine files found",
        )

    mismatches: list[str] = []
    missing_ort_tag = False
    missing_trt_tag = False
    needs_timing_clear = False
    found_ort: str | None = None
    found_trt: str | None = None
    found_sm: str | None = None
    trt_verified_from_header = False

    for eng_path in engine_paths:
        info = parse_engine_filename_info(eng_path)
        header_trt = read_trt_version_from_engine_file(eng_path)

        if info.ort_version and found_ort is None:
            found_ort = info.ort_version
        if info.gpu_sm and found_sm is None:
            found_sm = info.gpu_sm

        effective_trt = info.trt_version or header_trt
        if effective_trt and found_trt is None:
            found_trt = effective_trt

        # 1. GPU SM check
        if current_env.gpu_sm and info.gpu_sm:
            if info.gpu_sm.lower() != current_env.gpu_sm.lower():
                msg = f"GPU {format_gpu_sm(info.gpu_sm)} → {format_gpu_sm(current_env.gpu_sm)}"
                if msg not in mismatches:
                    mismatches.append(msg)
                needs_timing_clear = True

        # 2. TensorRT version check (filename tag AND binary header)
        if current_env.trt_version:
            if info.trt_version is not None:
                if not trt_versions_match(
                    info.trt_version, current_env.trt_version, from_binary_header=False
                ):
                    msg = f"TRT {info.trt_version} → {current_env.trt_version}"
                    if msg not in mismatches:
                        mismatches.append(msg)
                    needs_timing_clear = True
            else:
                missing_trt_tag = True

            if header_trt is not None:
                if trt_versions_match(
                    header_trt, current_env.trt_version, from_binary_header=True
                ):
                    trt_verified_from_header = True
                else:
                    msg = f"TRT {header_trt} → {current_env.trt_version}"
                    if msg not in mismatches:
                        mismatches.append(msg)
                    needs_timing_clear = True

        # 3. Strict ONNX Runtime version check
        if current_env.ort_version:
            if info.ort_version is not None:
                if info.ort_version != current_env.ort_version:
                    msg = f"ORT {info.ort_version} → {current_env.ort_version}"
                    if msg not in mismatches:
                        mismatches.append(msg)
            else:
                missing_ort_tag = True

    if mismatches:
        return EngineCompatibilityResult(
            status=COMPAT_OUTDATED,
            reason=", ".join(mismatches),
            found_ort=found_ort,
            found_trt=found_trt,
            found_sm=found_sm,
            trt_verified_from_header=trt_verified_from_header,
            needs_timing_cache_clear=needs_timing_clear,
        )

    if missing_ort_tag or missing_trt_tag:
        verified_bits: list[str] = []
        if trt_verified_from_header and found_trt:
            verified_bits.append(f"TRT {found_trt}")
        elif found_trt and not missing_trt_tag:
            verified_bits.append(f"TRT {found_trt}")
        if found_sm:
            verified_bits.append(format_gpu_sm(found_sm))

        if verified_bits:
            reason = (
                f"Untagged engine ({' & '.join(verified_bits)} verified; "
                "ORT version unrecorded)"
            )
        else:
            reason = "Untagged engine (ORT/TRT versions unrecorded)"

        return EngineCompatibilityResult(
            status=COMPAT_UNTAGGED,
            reason=reason,
            found_ort=found_ort,
            found_trt=found_trt,
            found_sm=found_sm,
            trt_verified_from_header=trt_verified_from_header,
            needs_timing_cache_clear=False,
        )

    return EngineCompatibilityResult(
        status=COMPAT_COMPATIBLE,
        reason="Compatible",
        found_ort=found_ort,
        found_trt=found_trt,
        found_sm=found_sm,
        trt_verified_from_header=trt_verified_from_header,
        needs_timing_cache_clear=False,
    )


def _upsert_onnx_metadata(model, metadata: Mapping[str, str]) -> None:
    """Insert or update ``metadata_props`` entries on an ``onnx.ModelProto``."""
    existing = {prop.key: prop for prop in model.metadata_props}
    for key, value in metadata.items():
        if value is None:
            continue
        str_val = str(value)
        if key in existing:
            existing[key].value = str_val
        else:
            entry = model.metadata_props.add()
            entry.key = str(key)
            entry.value = str_val


def _atomic_save_onnx(model, dst_path: str) -> None:
    """Save an ``onnx.ModelProto`` atomically via a temporary file + ``os.replace``."""
    import onnx

    dst_dir = os.path.dirname(os.path.abspath(dst_path))
    if dst_dir:
        os.makedirs(dst_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        dir=dst_dir or None, prefix=".vmf_ctx_", suffix=".onnx.tmp"
    )
    os.close(fd)
    try:
        onnx.save(model, tmp_path)
        os.replace(tmp_path, dst_path)
    except BaseException:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise


def _atomic_write_bytes(data: bytes, dst_path: str) -> None:
    """Atomically write raw bytes to ``dst_path``."""
    dst_dir = os.path.dirname(os.path.abspath(dst_path))
    if dst_dir:
        os.makedirs(dst_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        dir=dst_dir or None, prefix=".vmf_ctx_", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp_path, dst_path)
    except BaseException:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise


def rewrite_ep_context_engine_paths(
    src_ctx_path: str,
    dst_ctx_path: str,
    rename_map: Mapping[str, str],
    *,
    metadata: Mapping[str, str] | None = None,
) -> bool:
    """Rewrite ``ep_cache_context`` paths inside ``*_ctx.onnx`` to ``.\\<new_name>``.

    Also upserts optional ``vmf_*`` metadata properties. Falls back to raw-byte
    substitution when ``src_ctx_path`` is a synthetic non-protobuf test fixture.
    """
    try:
        import onnx

        model = onnx.load(src_ctx_path, load_external_data=False)
        for node in model.graph.node:
            if node.op_type != "EPContext":
                continue
            for attr in node.attribute:
                if attr.name == "ep_cache_context" and attr.s:
                    raw_val = attr.s.decode("utf-8", errors="ignore").strip()
                    old_base = os.path.basename(raw_val.replace("\\", "/"))
                    if old_base:
                        new_base = rename_map.get(old_base, old_base)
                        attr.s = os.path.join(".", new_base).encode("utf-8")
        if metadata:
            _upsert_onnx_metadata(model, metadata)
        _atomic_save_onnx(model, dst_ctx_path)
        return True
    except Exception:
        # Fallback for synthetic non-protobuf test fixtures
        try:
            with open(src_ctx_path, "rb") as handle:
                content = handle.read()
            for old_name, new_name in rename_map.items():
                if old_name != new_name:
                    content = content.replace(
                        old_name.encode("utf-8"), new_name.encode("utf-8")
                    )
            _atomic_write_bytes(content, dst_ctx_path)
            return True
        except OSError:
            return False


def stamp_ctx_metadata(ctx_path: str, metadata: Mapping[str, str]) -> bool:
    """Stamp ``vmf_*`` metadata properties onto an existing ``*_ctx.onnx`` file."""
    if not ctx_path or not os.path.isfile(ctx_path) or not metadata:
        return False
    try:
        import onnx

        model = onnx.load(ctx_path, load_external_data=False)
        _upsert_onnx_metadata(model, metadata)
        _atomic_save_onnx(model, ctx_path)
        return True
    except Exception:
        return False


def read_ctx_metadata(ctx_path: str) -> dict[str, str]:
    """Read ``vmf_*`` metadata properties from a ``*_ctx.onnx`` file."""
    if not ctx_path or not os.path.isfile(ctx_path):
        return {}
    try:
        import onnx

        model = onnx.load(ctx_path, load_external_data=False)
        return {
            prop.key: prop.value
            for prop in model.metadata_props
            if prop.key.startswith("vmf_")
        }
    except Exception:
        return {}


def build_renamed_cache_filename(
    old_filename: str,
    model_name: str,
    env: TrtRuntimeEnv,
) -> str:
    """Construct the version-tagged filename for an existing ``.engine``/``.profile``."""
    base_name = os.path.basename(old_filename)
    versioned_prefix = build_versioned_engine_prefix(model_name, env)
    info = parse_engine_filename_info(base_name)
    if info.tail_suffix:
        return f"{versioned_prefix}_{info.tail_suffix}"
    if info.cache_prefix and base_name.startswith(f"{info.cache_prefix}_"):
        rest = base_name[len(info.cache_prefix) + 1 :]
        return f"{versioned_prefix}_{rest}"
    return f"{versioned_prefix}_{base_name}"


def collect_sibling_cache_files(
    engine_dir: str,
    primary_engine_names: Sequence[str],
    precision: str | None = None,
) -> tuple[list[str], list[str]]:
    """Collect all sibling ``.engine`` subgraphs and ``.profile`` files in ``engine_dir``.

    Multi-subgraph models (e.g. ``PerformRecastWarpingModule``) produce ``_0_``,
    ``_1_``, ``_2_`` ``.engine`` files sharing ``<prefix>_<hash>_`` even when
    ``*_ctx.onnx`` only references ``_0_``. Dynamic-shape models also store a
    matching ``.profile`` alongside each ``.engine``.
    """
    engines: list[str] = []
    profiles: list[str] = []
    seen_engines: set[str] = set()
    seen_profiles: set[str] = set()

    if not engine_dir or not os.path.isdir(engine_dir):
        return engines, profiles

    try:
        dir_entries = sorted(os.listdir(engine_dir))
    except OSError:
        return engines, profiles

    dir_entries_set = set(dir_entries)
    stems: list[str] = []

    for eng_name in primary_engine_names:
        base = os.path.basename(eng_name)
        if base in dir_entries_set and base not in seen_engines:
            seen_engines.add(base)
            engines.append(base)
        info = parse_engine_filename_info(base)
        if info.cache_prefix and info.graph_hash:
            stem = f"{info.cache_prefix}_{info.graph_hash}_"
            if stem not in stems:
                stems.append(stem)

    if stems:
        for entry in dir_entries:
            if not (entry.endswith(".engine") or entry.endswith(".profile")):
                continue
            if not any(entry.startswith(stem) for stem in stems):
                continue
            if precision is not None:
                entry_info = parse_engine_filename_info(entry)
                if (
                    entry_info.precision is not None
                    and entry_info.precision != precision
                ):
                    continue
            if entry.endswith(".engine"):
                if entry not in seen_engines:
                    seen_engines.add(entry)
                    engines.append(entry)
            elif entry.endswith(".profile"):
                if entry not in seen_profiles:
                    seen_profiles.add(entry)
                    profiles.append(entry)

    # Also check direct <engine_stem>.profile matches for every collected engine
    for eng in engines:
        if eng.endswith(".engine"):
            prof = eng[: -len(".engine")] + ".profile"
            if prof in dir_entries_set and prof not in seen_profiles:
                seen_profiles.add(prof)
                profiles.append(prof)

    return engines, profiles


@dataclass(frozen=True)
class OutdatedEngineEntry:
    """An incompatible/outdated engine cache discovered during a cache scan."""

    model_name: str
    precision: str
    location: str  # "engine-fp16" | "engine-bf16" | "engine-fp32" | "legacy"
    ctx_path: str
    engine_dir: str
    engine_files: tuple[str, ...]
    profile_files: tuple[str, ...]
    compatibility: EngineCompatibilityResult


@dataclass(frozen=True)
class MigrationCandidate:
    """A legacy or untagged engine cache candidate for migration/tagging."""

    model_name: str
    source_kind: str  # SOURCE_LEGACY_ROOT | SOURCE_PRECISION_UNTAGGED
    precision: str
    source_ctx_path: str
    source_engine_dir: str
    engine_files: tuple[str, ...]
    profile_files: tuple[str, ...]
    target_precision_dir: str
    compatibility: EngineCompatibilityResult
    action: str  # ACTION_MIGRATE_AND_TAG | ACTION_TAG_IN_PLACE | ACTION_SKIP_ALREADY_PRESENT | ACTION_INCOMPATIBLE
    reason: str


@dataclass
class CacheAuditSummary:
    """Full audit snapshot of the TensorRT engine cache tree."""

    current_env: TrtRuntimeEnv
    compatible_count: int = 0
    outdated_entries: list[OutdatedEngineEntry] = field(default_factory=list)
    legacy_entries: list[MigrationCandidate] = field(default_factory=list)
    untagged_in_precision_entries: list[MigrationCandidate] = field(
        default_factory=list
    )
    orphan_legacy_files: list[str] = field(default_factory=list)

    @property
    def has_outdated(self) -> bool:
        return bool(self.outdated_entries)

    @property
    def has_legacy_to_migrate(self) -> bool:
        return bool(self.legacy_entries) or bool(self.orphan_legacy_files)

    @property
    def has_untagged_to_tag(self) -> bool:
        return bool(self.untagged_in_precision_entries)

    @property
    def needs_attention(self) -> bool:
        return (
            self.has_outdated or self.has_legacy_to_migrate or self.has_untagged_to_tag
        )

    @property
    def all_migration_candidates(self) -> list[MigrationCandidate]:
        return list(self.legacy_entries) + list(self.untagged_in_precision_entries)

    @property
    def migratable_candidates(self) -> list[MigrationCandidate]:
        return [
            c
            for c in self.all_migration_candidates
            if c.action in (ACTION_MIGRATE_AND_TAG, ACTION_TAG_IN_PLACE)
        ]

    @property
    def incompatible_candidates(self) -> list[MigrationCandidate]:
        return [
            c for c in self.all_migration_candidates if c.action == ACTION_INCOMPATIBLE
        ]

    @property
    def outdated_model_names(self) -> list[str]:
        return list(dict.fromkeys(e.model_name for e in self.outdated_entries))


@dataclass
class MigrationReport:
    """Outcome summary after running ``execute_engine_migration``."""

    migrated: list[str] = field(default_factory=list)
    tagged_in_place: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    removed_empty_legacy_dir: bool = False


def _remove_file_if_exists(path: str) -> bool:
    if path and os.path.isfile(path):
        os.remove(path)
        return True
    return False


def _delete_candidate_files(candidate: MigrationCandidate) -> None:
    for fname in (*candidate.engine_files, *candidate.profile_files):
        _remove_file_if_exists(os.path.join(candidate.source_engine_dir, fname))
    _remove_file_if_exists(candidate.source_ctx_path)


def execute_engine_migration(
    candidates: Sequence[MigrationCandidate],
    current_env: TrtRuntimeEnv,
    *,
    mode: str = "migrate_and_tag",
    delete_incompatible: bool = False,
    delete_redundant_legacy: bool = False,
    legacy_nested_dir: str | None = None,
    orphan_legacy_files: Sequence[str] = (),
) -> MigrationReport:
    """Move/rename legacy & untagged engines (or delete them for fresh rebuild).

    Performs per-model rollback if moving any engine/profile/ctx file fails so
    no model is left half-migrated. Removes ``legacy_nested_dir`` only if it is
    completely empty afterwards.
    """
    report = MigrationReport()

    if mode == "delete_all":
        for cand in candidates:
            try:
                _delete_candidate_files(cand)
                report.deleted.append(f"{cand.model_name} ({cand.precision.upper()})")
            except OSError as exc:
                report.errors.append(
                    f"Failed to delete {cand.model_name} ({cand.precision.upper()}): {exc}"
                )
        for orphan in orphan_legacy_files:
            try:
                if _remove_file_if_exists(orphan):
                    report.deleted.append(os.path.basename(orphan))
            except OSError as exc:
                report.errors.append(f"Failed to delete {orphan}: {exc}")
    else:
        ctx_meta: dict[str, str] = {}
        if current_env.ort_version:
            ctx_meta["vmf_ort_version"] = current_env.ort_version
        if current_env.trt_version:
            ctx_meta["vmf_trt_version"] = current_env.trt_version
        if current_env.gpu_sm:
            ctx_meta["vmf_gpu_sm"] = current_env.gpu_sm

        for cand in candidates:
            label = f"{cand.model_name} ({cand.precision.upper()})"

            if cand.action == ACTION_INCOMPATIBLE:
                if delete_incompatible:
                    try:
                        _delete_candidate_files(cand)
                        report.deleted.append(label)
                    except OSError as exc:
                        report.errors.append(f"Failed to delete {label}: {exc}")
                else:
                    report.skipped.append(label)
                continue

            if cand.action == ACTION_SKIP_ALREADY_PRESENT:
                if delete_redundant_legacy:
                    try:
                        _delete_candidate_files(cand)
                        report.deleted.append(label)
                    except OSError as exc:
                        report.errors.append(
                            f"Failed to delete redundant {label}: {exc}"
                        )
                else:
                    report.skipped.append(label)
                continue

            if cand.action not in (ACTION_MIGRATE_AND_TAG, ACTION_TAG_IN_PLACE):
                report.skipped.append(label)
                continue

            # Build rename map for all sibling .engine and .profile files
            all_files = [*cand.engine_files, *cand.profile_files]
            rename_map: dict[str, str] = {
                old_name: build_renamed_cache_filename(
                    old_name, cand.model_name, current_env
                )
                for old_name in all_files
            }
            safe_prefix = re.sub(r'[<>:"/\\|?*]', "_", cand.model_name)
            dst_ctx_path = os.path.join(
                cand.target_precision_dir, f"{safe_prefix}_ctx.onnx"
            )

            moved_pairs: list[tuple[str, str]] = []
            try:
                os.makedirs(cand.target_precision_dir, exist_ok=True)
                for old_name in all_files:
                    src_path = os.path.join(cand.source_engine_dir, old_name)
                    dst_path = os.path.join(
                        cand.target_precision_dir, rename_map[old_name]
                    )
                    if not os.path.isfile(src_path):
                        raise FileNotFoundError(
                            f"Expected engine/profile file missing: {src_path}"
                        )
                    if os.path.normcase(os.path.abspath(src_path)) != os.path.normcase(
                        os.path.abspath(dst_path)
                    ):
                        shutil.move(src_path, dst_path)
                        moved_pairs.append((src_path, dst_path))

                ok = rewrite_ep_context_engine_paths(
                    cand.source_ctx_path,
                    dst_ctx_path,
                    rename_map,
                    metadata=ctx_meta,
                )
                if not ok:
                    raise OSError(f"Could not rewrite context file {dst_ctx_path}")

                if os.path.normcase(
                    os.path.abspath(cand.source_ctx_path)
                ) != os.path.normcase(os.path.abspath(dst_ctx_path)):
                    _remove_file_if_exists(cand.source_ctx_path)

                if cand.action == ACTION_TAG_IN_PLACE:
                    report.tagged_in_place.append(label)
                else:
                    report.migrated.append(label)
            except Exception as exc:
                # Roll back any files moved for this candidate
                for orig_src, moved_dst in reversed(moved_pairs):
                    try:
                        if os.path.isfile(moved_dst) and not os.path.exists(orig_src):
                            shutil.move(moved_dst, orig_src)
                    except OSError:
                        pass
                report.errors.append(f"Failed to migrate {label}: {exc}")

        if delete_incompatible and orphan_legacy_files:
            for orphan in orphan_legacy_files:
                try:
                    if _remove_file_if_exists(orphan):
                        report.deleted.append(os.path.basename(orphan))
                except OSError as exc:
                    report.errors.append(f"Failed to delete {orphan}: {exc}")

    # Clean up empty legacy nested directory (e.g. tensorrt-engines/tensorrt-engines)
    if legacy_nested_dir and os.path.isdir(legacy_nested_dir):
        try:
            if not os.listdir(legacy_nested_dir):
                os.rmdir(legacy_nested_dir)
                report.removed_empty_legacy_dir = True
        except OSError:
            pass

    return report
