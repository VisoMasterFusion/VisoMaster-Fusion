"""Unit tests for TensorRT engine version tagging, header parsing, and migration."""

from __future__ import annotations

import os
from pathlib import Path

import onnx
from onnx import TensorProto, helper

from app.helpers.trt_engine_versioning import (
    ACTION_INCOMPATIBLE,
    ACTION_MIGRATE_AND_TAG,
    ACTION_SKIP_ALREADY_PRESENT,
    ACTION_TAG_IN_PLACE,
    COMPAT_COMPATIBLE,
    COMPAT_OUTDATED,
    COMPAT_UNTAGGED,
    SOURCE_LEGACY_ROOT,
    SOURCE_PRECISION_UNTAGGED,
    EngineCompatibilityResult,
    MigrationCandidate,
    TrtRuntimeEnv,
    build_renamed_cache_filename,
    build_versioned_engine_prefix,
    collect_sibling_cache_files,
    evaluate_engine_compatibility,
    execute_engine_migration,
    parse_engine_filename_info,
    read_ctx_metadata,
    read_trt_version_from_engine_file,
    rewrite_ep_context_engine_paths,
    stamp_ctx_metadata,
    strip_version_tag_from_prefix,
    trt_versions_match,
)


def _make_ftrt_engine_bytes(major: int, minor: int, patch: int, build: int) -> bytes:
    """Create a minimal synthetic TensorRT 10 ``ftrt`` binary header (32 bytes)."""
    header = bytearray(32)
    header[0:4] = b"ftrt"
    header[8] = 2
    header[24] = major
    header[25] = minor
    header[26] = patch
    header[27] = build
    header[28:32] = b"qtrt"
    return bytes(header)


def _make_ep_context_onnx(path: Path, engine_rel_path: str) -> None:
    """Write a valid minimal ONNX ``EPContext`` model referencing ``engine_rel_path``."""
    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 64, 64])
    out = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 64, 64])
    node = helper.make_node(
        "EPContext",
        inputs=["input"],
        outputs=["output"],
        name="EPContext",
        domain="com.microsoft",
        embed_mode=0,
        ep_cache_context=engine_rel_path,
        hardware_architecture="120",
        source="TensorrtExecutionProvider",
    )
    graph = helper.make_graph([node], "TRTKernel_graph_main_graph_123_0", [inp], [out])
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid("com.microsoft", 1),
        ],
    )
    onnx.save(model, str(path))


def _read_ep_cache_context_attr(ctx_path: Path) -> str:
    model = onnx.load(str(ctx_path), load_external_data=False)
    for node in model.graph.node:
        if node.op_type == "EPContext":
            for attr in node.attribute:
                if attr.name == "ep_cache_context":
                    return attr.s.decode("utf-8")
    raise AssertionError(f"No EPContext ep_cache_context attribute found in {ctx_path}")


def test_runtime_env_tags_and_formatting():
    full = TrtRuntimeEnv("1.32.0", "10.16.1.11", "sm120")
    assert full.version_tag() == "ort1.32.0_trt10.16.1.11"
    assert full.format_summary() == "ORT 1.32.0 · TRT 10.16.1.11 · sm_120"
    assert (
        build_versioned_engine_prefix("AlphaFace", full)
        == "AlphaFace_ort1.32.0_trt10.16.1.11"
    )

    ort_only = TrtRuntimeEnv("1.24.0", None, None)
    assert ort_only.version_tag() == "ort1.24.0"
    assert ort_only.format_summary() == "ORT 1.24.0"
    assert build_versioned_engine_prefix("AlphaFace", ort_only) == "AlphaFace_ort1.24.0"

    trt_only = TrtRuntimeEnv(None, "10.16.1.11", "sm89")
    assert trt_only.version_tag() == "trt10.16.1.11"
    assert trt_only.format_summary() == "TRT 10.16.1.11 · sm_89"

    empty = TrtRuntimeEnv(None, None, None)
    assert empty.version_tag() == ""
    assert build_versioned_engine_prefix("AlphaFace", empty) == "AlphaFace"

    assert (
        strip_version_tag_from_prefix("AlphaFace_ort1.32.0_trt10.16.1.11")
        == "AlphaFace"
    )
    assert strip_version_tag_from_prefix("GFPGANv1.4_ort1.32.0") == "GFPGANv1.4"
    assert strip_version_tag_from_prefix(
        "InStyleSwapper256 Version A_trt10.16.1.11"
    ) == ("InStyleSwapper256 Version A")
    assert (
        strip_version_tag_from_prefix("combo_relu3_3_relu3_1")
        == "combo_relu3_3_relu3_1"
    )


def test_parse_engine_filename_info_handles_all_model_name_shapes():
    # Versioned FP16 with spaces
    info_space = parse_engine_filename_info(
        "InStyleSwapper256 Version A_ort1.32.0_trt10.16.1.11_1827577625224594591_0_fp16_sm120.engine"
    )
    assert info_space.base_prefix == "InStyleSwapper256 Version A"
    assert (
        info_space.cache_prefix == "InStyleSwapper256 Version A_ort1.32.0_trt10.16.1.11"
    )
    assert info_space.ort_version == "1.32.0"
    assert info_space.trt_version == "10.16.1.11"
    assert info_space.graph_hash == "1827577625224594591"
    assert info_space.subgraph_idx == "0"
    assert info_space.precision == "fp16"
    assert info_space.gpu_sm == "sm120"
    assert info_space.is_legacy_ort_prefix is False

    # Versioned BF16 with dot in model name
    info_dot = parse_engine_filename_info(
        "GFPGANv1.4_ort1.32.0_trt10.16.1.11_2252003055349200133_0_bf16_sm120.engine"
    )
    assert info_dot.base_prefix == "GFPGANv1.4"
    assert info_dot.ort_version == "1.32.0"
    assert info_dot.trt_version == "10.16.1.11"
    assert info_dot.precision == "bf16"

    # Model name with underscore+digits + .profile
    info_combo = parse_engine_filename_info(
        "combo_relu3_3_relu3_1_ort1.32.0_trt10.16.1.11_12147378356678857873_0_fp16_sm120.profile"
    )
    assert info_combo.base_prefix == "combo_relu3_3_relu3_1"
    assert info_combo.graph_hash == "12147378356678857873"
    assert info_combo.ort_version == "1.32.0"
    assert info_combo.trt_version == "10.16.1.11"
    assert info_combo.precision == "fp16"

    # Untagged FP32 multi-subgraph
    info_sub = parse_engine_filename_info(
        "PerformRecastWarpingModule_14025547295793144371_2_sm120.engine"
    )
    assert info_sub.base_prefix == "PerformRecastWarpingModule"
    assert info_sub.ort_version is None
    assert info_sub.trt_version is None
    assert info_sub.subgraph_idx == "2"
    assert info_sub.precision == "fp32"
    assert info_sub.gpu_sm == "sm120"

    # Legacy ORT default prefix
    info_legacy = parse_engine_filename_info(
        "TensorrtExecutionProvider_TRTKernel_graph_main_graph_6096219784231617702_0_fp16_sm120.engine"
    )
    assert info_legacy.is_legacy_ort_prefix is True
    assert info_legacy.graph_hash == "6096219784231617702"
    assert info_legacy.precision == "fp16"
    assert info_legacy.tail_suffix == "6096219784231617702_0_fp16_sm120.engine"


def test_read_trt_version_from_ftrt_binary_header(tmp_path):
    eng_valid = tmp_path / "ok.engine"
    eng_valid.write_bytes(_make_ftrt_engine_bytes(10, 16, 1, 11))
    assert read_trt_version_from_engine_file(str(eng_valid)) == "10.16.1.11"

    eng_old = tmp_path / "old.engine"
    eng_old.write_bytes(_make_ftrt_engine_bytes(10, 15, 0, 1))
    assert read_trt_version_from_engine_file(str(eng_old)) == "10.15.0.1"

    eng_bad = tmp_path / "not_trt.engine"
    eng_bad.write_bytes(b"not-a-tensorrt-plan-file-at-all")
    assert read_trt_version_from_engine_file(str(eng_bad)) is None

    eng_short = tmp_path / "short.engine"
    eng_short.write_bytes(b"ftrt\x00\x00")
    assert read_trt_version_from_engine_file(str(eng_short)) is None

    assert read_trt_version_from_engine_file(str(tmp_path / "missing.engine")) is None

    assert trt_versions_match("10.16.1.11", "10.16.1.11") is True
    assert trt_versions_match("10.16.1.11", "10.16.1.12") is False
    assert trt_versions_match("10.16.1.11", "10.16.1", from_binary_header=True) is True
    assert trt_versions_match("10.16.2.11", "10.16.1", from_binary_header=True) is False


def test_evaluate_engine_compatibility_strict_rules(tmp_path):
    cur_env = TrtRuntimeEnv("1.32.0", "10.16.1.11", "sm120")

    # 1. Exact match -> compatible
    good_eng = tmp_path / "AlphaFace_ort1.32.0_trt10.16.1.11_111_0_fp16_sm120.engine"
    good_eng.write_bytes(_make_ftrt_engine_bytes(10, 16, 1, 11))
    res_ok = evaluate_engine_compatibility([str(good_eng)], cur_env)
    assert res_ok.status == COMPAT_COMPATIBLE
    assert res_ok.needs_timing_cache_clear is False
    assert res_ok.found_ort == "1.32.0"
    assert res_ok.found_trt == "10.16.1.11"
    assert res_ok.found_sm == "sm120"

    # 2. Strict ORT patch mismatch -> outdated (timing cache clear not required)
    ort_old = tmp_path / "AlphaFace_ort1.31.9_trt10.16.1.11_111_0_fp16_sm120.engine"
    ort_old.write_bytes(_make_ftrt_engine_bytes(10, 16, 1, 11))
    res_ort = evaluate_engine_compatibility([str(ort_old)], cur_env)
    assert res_ort.status == COMPAT_OUTDATED
    assert "ORT 1.31.9 → 1.32.0" in res_ort.reason
    assert res_ort.needs_timing_cache_clear is False

    # 3. TRT mismatch in filename tag -> outdated + needs timing cache clear
    trt_old = tmp_path / "AlphaFace_ort1.32.0_trt10.15.0.1_111_0_fp16_sm120.engine"
    trt_old.write_bytes(_make_ftrt_engine_bytes(10, 15, 0, 1))
    res_trt = evaluate_engine_compatibility([str(trt_old)], cur_env)
    assert res_trt.status == COMPAT_OUTDATED
    assert "TRT 10.15.0.1 → 10.16.1.11" in res_trt.reason
    assert res_trt.needs_timing_cache_clear is True

    # 4. GPU SM mismatch -> outdated + needs timing cache clear
    sm_old = tmp_path / "AlphaFace_ort1.32.0_trt10.16.1.11_111_0_fp16_sm89.engine"
    sm_old.write_bytes(_make_ftrt_engine_bytes(10, 16, 1, 11))
    res_sm = evaluate_engine_compatibility([str(sm_old)], cur_env)
    assert res_sm.status == COMPAT_OUTDATED
    assert "GPU sm_89 → sm_120" in res_sm.reason
    assert res_sm.needs_timing_cache_clear is True

    # 5. Untagged engine with MATCHING ftrt header + SM -> untagged (verified TRT)
    untagged_ok = tmp_path / "AlphaFace_111_0_fp16_sm120.engine"
    untagged_ok.write_bytes(_make_ftrt_engine_bytes(10, 16, 1, 11))
    res_untagged = evaluate_engine_compatibility([str(untagged_ok)], cur_env)
    assert res_untagged.status == COMPAT_UNTAGGED
    assert res_untagged.trt_verified_from_header is True
    assert res_untagged.found_trt == "10.16.1.11"
    assert res_untagged.found_ort is None
    assert res_untagged.needs_timing_cache_clear is False

    # 6. Untagged engine with OLD ftrt header -> outdated (hard incompatible!)
    untagged_old_trt = tmp_path / "FaceParser_222_0_fp16_sm120.engine"
    untagged_old_trt.write_bytes(_make_ftrt_engine_bytes(10, 15, 0, 1))
    res_untagged_old = evaluate_engine_compatibility([str(untagged_old_trt)], cur_env)
    assert res_untagged_old.status == COMPAT_OUTDATED
    assert "TRT 10.15.0.1 → 10.16.1.11" in res_untagged_old.reason
    assert res_untagged_old.needs_timing_cache_clear is True


def test_rewrite_ep_context_and_metadata_stamping_real_onnx(tmp_path):
    src_ctx = tmp_path / "legacy_ctx.onnx"
    dst_ctx = tmp_path / "engine-fp16" / "AlphaFace_ctx.onnx"
    old_eng = "AlphaFace_6096219784231617702_0_fp16_sm120.engine"
    new_eng = (
        "AlphaFace_ort1.32.0_trt10.16.1.11_6096219784231617702_0_fp16_sm120.engine"
    )

    _make_ep_context_onnx(src_ctx, f"tensorrt-engines\\{old_eng}")
    ok = rewrite_ep_context_engine_paths(
        str(src_ctx),
        str(dst_ctx),
        {old_eng: new_eng},
        metadata={
            "vmf_ort_version": "1.32.0",
            "vmf_trt_version": "10.16.1.11",
            "vmf_gpu_sm": "sm120",
        },
    )
    assert ok is True
    assert dst_ctx.is_file()
    assert _read_ep_cache_context_attr(dst_ctx) == os.path.join(".", new_eng)
    meta = read_ctx_metadata(str(dst_ctx))
    assert meta["vmf_ort_version"] == "1.32.0"
    assert meta["vmf_trt_version"] == "10.16.1.11"
    assert meta["vmf_gpu_sm"] == "sm120"

    assert stamp_ctx_metadata(str(dst_ctx), {"vmf_opt_level": "1"}) is True
    meta2 = read_ctx_metadata(str(dst_ctx))
    assert meta2["vmf_opt_level"] == "1"
    assert meta2["vmf_ort_version"] == "1.32.0"


def test_collect_siblings_and_execute_full_migration(tmp_path):
    env = TrtRuntimeEnv("1.32.0", "10.16.1.11", "sm120")
    root = tmp_path / "tensorrt-engines"
    nested = root / "tensorrt-engines"
    fp16_dir = root / "engine-fp16"
    fp32_dir = root / "engine-fp32"
    dfm_dir = root / "dfm_caches" / "test_dfm"
    nested.mkdir(parents=True)
    fp16_dir.mkdir(parents=True)
    fp32_dir.mkdir(parents=True)
    dfm_dir.mkdir(parents=True)

    # Untouched files that migration must NEVER disturb
    timing_file = root / "TensorrtExecutionProvider_cache_sm120.timing"
    timing_file.write_bytes(b"timing")
    dfm_file = dfm_dir / "test_dfm.engine"
    dfm_file.write_bytes(b"dfm")

    # Case 1: Legacy explicit engine + .profile in nested dir
    rf_eng = "RetinaFace_117_0_fp16_sm120.engine"
    rf_prof = "RetinaFace_117_0_fp16_sm120.profile"
    rf_ctx = root / "RetinaFace_ctx.onnx"
    _make_ep_context_onnx(rf_ctx, f"tensorrt-engines\\{rf_eng}")
    (nested / rf_eng).write_bytes(_make_ftrt_engine_bytes(10, 16, 1, 11))
    (nested / rf_prof).write_bytes(b"profile")

    # Case 2: Legacy multi-subgraph engine (PerformRecastWarpingModule _0_, _1_, _2_)
    pr_e0 = "PerformRecastWarpingModule_555_0_sm120.engine"
    pr_e1 = "PerformRecastWarpingModule_555_1_sm120.engine"
    pr_e2 = "PerformRecastWarpingModule_555_2_sm120.engine"
    pr_ctx = root / "PerformRecastWarpingModule_ctx.onnx"
    _make_ep_context_onnx(pr_ctx, f"tensorrt-engines\\{pr_e0}")
    for e in (pr_e0, pr_e1, pr_e2):
        (nested / e).write_bytes(_make_ftrt_engine_bytes(10, 16, 1, 11))

    sib_engs, sib_profs = collect_sibling_cache_files(str(nested), [pr_e0], "fp32")
    assert set(sib_engs) == {pr_e0, pr_e1, pr_e2}
    assert sib_profs == []

    # Case 3: Legacy ORT-prefixed (TensorrtExecutionProvider_TRTKernel_...) engine
    leg_eng = (
        "TensorrtExecutionProvider_TRTKernel_graph_main_graph_999_0_fp16_sm120.engine"
    )
    leg_ctx = root / "faceparser_resnet34_ctx.onnx"
    _make_ep_context_onnx(leg_ctx, f"tensorrt-engines\\{leg_eng}")
    (nested / leg_eng).write_bytes(_make_ftrt_engine_bytes(10, 16, 1, 11))

    # Case 4: Untagged engine already inside engine-fp16/ -> tag in place
    af_eng = "AlphaFace_888_0_fp16_sm120.engine"
    af_ctx = fp16_dir / "AlphaFace_ctx.onnx"
    _make_ep_context_onnx(af_ctx, f".\\{af_eng}")
    (fp16_dir / af_eng).write_bytes(_make_ftrt_engine_bytes(10, 16, 1, 11))

    # Case 5: Incompatible legacy engine (wrong TRT header)
    bad_eng = "MODNet_444_0_fp16_sm120.engine"
    bad_ctx = root / "MODNet_ctx.onnx"
    _make_ep_context_onnx(bad_ctx, f"tensorrt-engines\\{bad_eng}")
    (nested / bad_eng).write_bytes(_make_ftrt_engine_bytes(10, 15, 0, 1))

    # Case 6: Skip already present in precision folder
    dup_eng = "XSeg_333_0_sm120.engine"
    dup_ctx = root / "XSeg_ctx.onnx"
    _make_ep_context_onnx(dup_ctx, f"tensorrt-engines\\{dup_eng}")
    (nested / dup_eng).write_bytes(_make_ftrt_engine_bytes(10, 16, 1, 11))
    existing_xseg = fp32_dir / "XSeg_ort1.32.0_trt10.16.1.11_333_0_sm120.engine"
    existing_xseg.write_bytes(b"already-built")

    candidates = [
        MigrationCandidate(
            model_name="RetinaFace",
            source_kind=SOURCE_LEGACY_ROOT,
            precision="fp16",
            source_ctx_path=str(rf_ctx),
            source_engine_dir=str(nested),
            engine_files=(rf_eng,),
            profile_files=(rf_prof,),
            target_precision_dir=str(fp16_dir),
            compatibility=evaluate_engine_compatibility([str(nested / rf_eng)], env),
            action=ACTION_MIGRATE_AND_TAG,
            reason="verified",
        ),
        MigrationCandidate(
            model_name="PerformRecastWarpingModule",
            source_kind=SOURCE_LEGACY_ROOT,
            precision="fp32",
            source_ctx_path=str(pr_ctx),
            source_engine_dir=str(nested),
            engine_files=tuple(sib_engs),
            profile_files=(),
            target_precision_dir=str(fp32_dir),
            compatibility=evaluate_engine_compatibility([str(nested / pr_e0)], env),
            action=ACTION_MIGRATE_AND_TAG,
            reason="verified",
        ),
        MigrationCandidate(
            model_name="FaceParser",
            source_kind=SOURCE_LEGACY_ROOT,
            precision="fp16",
            source_ctx_path=str(leg_ctx),
            source_engine_dir=str(nested),
            engine_files=(leg_eng,),
            profile_files=(),
            target_precision_dir=str(fp16_dir),
            compatibility=evaluate_engine_compatibility([str(nested / leg_eng)], env),
            action=ACTION_MIGRATE_AND_TAG,
            reason="verified",
        ),
        MigrationCandidate(
            model_name="AlphaFace",
            source_kind=SOURCE_PRECISION_UNTAGGED,
            precision="fp16",
            source_ctx_path=str(af_ctx),
            source_engine_dir=str(fp16_dir),
            engine_files=(af_eng,),
            profile_files=(),
            target_precision_dir=str(fp16_dir),
            compatibility=evaluate_engine_compatibility([str(fp16_dir / af_eng)], env),
            action=ACTION_TAG_IN_PLACE,
            reason="verified",
        ),
        MigrationCandidate(
            model_name="MODNet",
            source_kind=SOURCE_LEGACY_ROOT,
            precision="fp16",
            source_ctx_path=str(bad_ctx),
            source_engine_dir=str(nested),
            engine_files=(bad_eng,),
            profile_files=(),
            target_precision_dir=str(fp16_dir),
            compatibility=EngineCompatibilityResult(
                status=COMPAT_OUTDATED,
                reason="TRT 10.15.0.1 → 10.16.1.11",
                needs_timing_cache_clear=True,
            ),
            action=ACTION_INCOMPATIBLE,
            reason="Incompatible: TRT 10.15.0.1 → 10.16.1.11",
        ),
        MigrationCandidate(
            model_name="XSeg",
            source_kind=SOURCE_LEGACY_ROOT,
            precision="fp32",
            source_ctx_path=str(dup_ctx),
            source_engine_dir=str(nested),
            engine_files=(dup_eng,),
            profile_files=(),
            target_precision_dir=str(fp32_dir),
            compatibility=evaluate_engine_compatibility([str(nested / dup_eng)], env),
            action=ACTION_SKIP_ALREADY_PRESENT,
            reason="Already built",
        ),
    ]

    report = execute_engine_migration(
        candidates,
        env,
        mode="migrate_and_tag",
        delete_incompatible=True,
        delete_redundant_legacy=True,
        legacy_nested_dir=str(nested),
    )

    assert report.errors == []
    assert len(report.migrated) == 3
    assert len(report.tagged_in_place) == 1
    assert len(report.deleted) == 2
    assert report.removed_empty_legacy_dir is True
    assert not nested.exists()

    # RetinaFace engine + profile moved & renamed, ctx rewritten
    rf_new = build_renamed_cache_filename(rf_eng, "RetinaFace", env)
    rf_prof_new = build_renamed_cache_filename(rf_prof, "RetinaFace", env)
    assert (fp16_dir / rf_new).is_file()
    assert (fp16_dir / rf_prof_new).is_file()
    assert not rf_ctx.exists()
    assert _read_ep_cache_context_attr(
        fp16_dir / "RetinaFace_ctx.onnx"
    ) == os.path.join(".", rf_new)

    # PerformRecastWarpingModule: all 3 subgraphs moved & renamed!
    for sub in (pr_e0, pr_e1, pr_e2):
        assert (
            fp32_dir
            / build_renamed_cache_filename(sub, "PerformRecastWarpingModule", env)
        ).is_file()

    # FaceParser: legacy ORT prefix renamed cleanly to versioned model prefix!
    fp_new = "FaceParser_ort1.32.0_trt10.16.1.11_999_0_fp16_sm120.engine"
    assert (fp16_dir / fp_new).is_file()
    assert _read_ep_cache_context_attr(
        fp16_dir / "FaceParser_ctx.onnx"
    ) == os.path.join(".", fp_new)

    # AlphaFace: tagged in place!
    af_new = "AlphaFace_ort1.32.0_trt10.16.1.11_888_0_fp16_sm120.engine"
    assert (fp16_dir / af_new).is_file()
    assert not (fp16_dir / af_eng).exists()
    assert _read_ep_cache_context_attr(af_ctx) == os.path.join(".", af_new)

    # Incompatible & redundant legacy deleted, existing XSeg untouched
    assert not bad_ctx.exists()
    assert not dup_ctx.exists()
    assert existing_xseg.read_bytes() == b"already-built"

    # Timing cache and dfm_caches completely untouched!
    assert timing_file.read_bytes() == b"timing"
    assert dfm_file.read_bytes() == b"dfm"
