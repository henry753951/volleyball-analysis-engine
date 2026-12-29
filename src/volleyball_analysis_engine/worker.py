"""Durable outbound worker entrypoint using the central SDK."""

from __future__ import annotations

import asyncio
import ctypes
import gc
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path
from threading import Lock
from typing import cast
from uuid import UUID

from volleyball_monitoring_ai import (
    AIJobRequest,
    IdentityPreviewJobRequest,
    ProviderAnalysisJobRequest,
    ProviderWorkCapabilities,
    ProviderWorkContext,
    ProviderWorkerClient,
    ProviderWorkerConfig,
    ProviderWorkHandler,
    RallyScanJobRequest,
    ReidAssociationJobRequest,
    ReidFeatureJobRequest,
)
from volleyball_monitoring_ai.provider_work import ProviderWorkKind

from .config import Settings
from .court_finder import RECIPE as COURT_FIND_RECIPE
from .court_finder import CourtFinder, build_court_artifact
from .fixed_court import FixedCourtLibrary, marked_court
from .identity_preview_job import IdentityPreviewInputs, build_identity_preview_artifacts
from .jersey_numbers import JerseyNumberFinder
from .mono_ball import MonoBall
from .multitask_provider import VolleyballMultitaskObservationProvider
from .nested_reid import NestedPartDescriptorExtractor, NestedReidPaths
from .perframe_provider import PerframeObservationProvider, motion_recorder
from .perframe_runner import PerframeRunner
from .pipeline import AnalysisPipeline, PipelineConfig
from .rally_scan import (
    RECIPE as RALLY_SCAN_RECIPE,
)
from .rally_scan import (
    RallyScanner,
    SourceSegment,
    build_rally_scan_artifact,
)
from .reid_association_job import (
    ReidAssociationInputs,
    build_reid_association_artifacts,
)
from .reid_feature_job import (
    ReidFeatureInputs,
    SportsOsnetCropEncoder,
    build_reid_feature_artifacts,
)
from .unified_perception import UnifiedPerception
from .unified_provider import UnifiedObservationProvider


def match_bank_descriptor_artifacts(
    bank_payload: dict[str, object],
    historical_inputs: list[tuple[str, str, bytes]],
) -> dict[str, bytes]:
    """Resolve stable bank artifact IDs to this job's ephemeral input artifacts."""
    remaining = list(historical_inputs)
    resolved: dict[str, bytes] = {}
    raw_evidence_artifacts = bank_payload.get("evidence_artifacts", [])
    if not isinstance(raw_evidence_artifacts, list):
        message = "ReID bank evidence_artifacts must be a list"
        raise TypeError(message)
    evidence_artifacts = cast("list[object]", raw_evidence_artifacts)
    for candidate in evidence_artifacts:
        if not isinstance(candidate, dict):
            message = "ReID bank evidence artifact must be an object"
            raise TypeError(message)
        row = cast("dict[str, object]", candidate)
        logical_id = str(row.get("artifact_id", ""))
        expected_sha = str(row.get("sha256", "")).lower()
        match_index = next(
            (index for index, (_, sha256, _) in enumerate(remaining) if sha256 == expected_sha),
            None,
        )
        if not logical_id or logical_id in resolved or match_index is None:
            message = "historical descriptor inputs do not match the bank snapshot"
            raise ValueError(message)
        _, _, data = remaining.pop(match_index)
        resolved[logical_id] = data
    if remaining:
        message = "historical descriptor inputs do not match the bank snapshot"
        raise ValueError(message)
    return resolved


LOGGER = logging.getLogger(__name__)
FORGOTTEN_SECONDS = 86_400
_GIVE_BACK_EVERY_S = 10.0
_gave_back = Lock()
_last_given = [-_GIVE_BACK_EVERY_S]


def give_back_memory() -> bool:
    """Return what finished jobs freed to the system.

    The C library keeps it for every thread that ever decoded a picture. After a quarter of an hour
    of a live match that was more than ten gigabytes, on a computer that also runs the site.
    """
    with _gave_back:
        if time.monotonic() - _last_given[0] < _GIVE_BACK_EVERY_S:
            return False
        _last_given[0] = time.monotonic()
    gc.collect()
    trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
    if trim is None:
        return False
    trim(0)
    return True


def tidied(handler: ProviderWorkHandler) -> ProviderWorkHandler:
    """Remove the files of a job when it ends; the results are stored and a retry loads anew."""

    async def run(context: ProviderWorkContext) -> None:
        try:
            work = handler(context)
            if work is not None:
                await work
        finally:
            await asyncio.to_thread(shutil.rmtree, context.workspace, ignore_errors=True)
            await asyncio.to_thread(give_back_memory)

    return run


def remove_forgotten(workspace: Path, now: float) -> int:
    """Remove what jobs left behind that ended with the whole process."""
    removed = 0
    for path in workspace.iterdir() if workspace.is_dir() else ():
        try:
            UUID(path.name)
            old = path.is_dir() and now - path.stat().st_mtime > FORGOTTEN_SECONDS
        except (ValueError, OSError):
            continue
        if old:
            shutil.rmtree(path, ignore_errors=True)
            removed += 1
    return removed


def provider_work_capabilities(settings: Settings) -> ProviderWorkCapabilities:
    """Advertise only handlers that are executable through Provider Work v2."""
    work_capabilities = [
        {
            "work_kind": "ANALYSIS",
            "request_schema_versions": ["1.0.0"],
            "result_schema_versions": ["1.0.0"],
            "accepted_input_artifact_kinds": ["CANONICAL_CLIP"],
            "produced_artifact_kinds": [
                "ANALYSIS_DATA",
                "ANALYSIS_EVIDENCE_MANIFEST",
                "PERSON_POSE_EVIDENCE_MANIFEST",
                "PERSON_POSE_EVIDENCE_CHUNK",
                "PLAYER_CROP_SOURCE_MANIFEST",
            ],
            "model_recipe_namespaces": ["analysis/base-every-frame-pose-v1"],
            "hardware": {"accelerator": "CUDA"},
            "max_concurrency": settings.analysis_concurrency,
        }
    ]
    if settings.reid_feature_enabled:
        produced_artifact_kinds = [
            "REID_FEATURE_RESULT",
            "REID_DESCRIPTOR_BUNDLE",
        ]
        model_recipe_namespaces = [
            "dinov2/vits14-reg/v1",
            "sports-osnet/x1/v1",
            "kpr/coco17-prompt/v1",
            "kpr/plain/v1",
        ]
        work_capabilities.append(
            {
                "work_kind": "REID_FEATURE_EXTRACTION",
                "request_schema_versions": ["2.0.0"],
                "result_schema_versions": ["2.0.0"],
                "accepted_input_artifact_kinds": [
                    "CANONICAL_CLIP",
                    "ANALYSIS_DATA",
                    "ANALYSIS_EVIDENCE_MANIFEST",
                    "PERSON_POSE_EVIDENCE_MANIFEST",
                    "PERSON_POSE_EVIDENCE_CHUNK",
                    "PLAYER_CROP_SOURCE_MANIFEST",
                    "REID_ROSTER_SNAPSHOT",
                ],
                "produced_artifact_kinds": produced_artifact_kinds,
                "model_recipe_namespaces": model_recipe_namespaces,
                "hardware": {"accelerator": "CUDA"},
                "max_concurrency": settings.max_concurrency,
            }
        )
    if settings.reid_association_enabled:
        work_capabilities.append(
            {
                "work_kind": "REID_ASSOCIATION",
                "request_schema_versions": ["2.0.0"],
                "result_schema_versions": ["2.0.0"],
                "accepted_input_artifact_kinds": [
                    "REID_FEATURE_RESULT",
                    "REID_DESCRIPTOR_BUNDLE",
                    "REID_BANK_SNAPSHOT",
                    "REID_ROSTER_SNAPSHOT",
                ],
                "produced_artifact_kinds": ["REID_ASSOCIATION_RESULT"],
                "model_recipe_namespaces": ["reid/nested-part-v2"],
                "hardware": {"accelerator": "ANY"},
                "max_concurrency": settings.max_concurrency,
            }
        )
    if settings.identity_preview_enabled:
        work_capabilities.append(
            {
                "work_kind": "IDENTITY_PREVIEW_GENERATION",
                "request_schema_versions": ["1.1.0"],
                "result_schema_versions": ["1.0.0"],
                "accepted_input_artifact_kinds": [
                    "CANONICAL_CLIP",
                    "PERSON_POSE_EVIDENCE_MANIFEST",
                    "PERSON_POSE_EVIDENCE_CHUNK",
                    "PLAYER_CROP_SOURCE_MANIFEST",
                ],
                "produced_artifact_kinds": [
                    "IDENTITY_PREVIEW",
                    "IDENTITY_PREVIEW_RESULT",
                ],
                "model_recipe_namespaces": ["identity-preview/animated-webp/v1"],
                "hardware": {"accelerator": "ANY"},
                "max_concurrency": settings.max_concurrency,
            }
        )
    if settings.rally_scan_enabled:
        work_capabilities.append(
            {
                "work_kind": "RALLY_SCAN",
                "request_schema_versions": ["1.0.0"],
                "result_schema_versions": ["1.0.0"],
                "accepted_input_artifact_kinds": ["DVR_INIT_SEGMENT", "DVR_MEDIA_SEGMENT"],
                "produced_artifact_kinds": ["RALLY_SCAN_RESULT"],
                "model_recipe_namespaces": [RALLY_SCAN_RECIPE, COURT_FIND_RECIPE],
                "hardware": {"accelerator": "CUDA"},
                "max_concurrency": 1,
            }
        )
    work_capabilities = [
        item
        for item in work_capabilities
        if settings.role == "all"
        or (item["work_kind"] == "ANALYSIS") == (settings.role == "analysis")
    ]
    return ProviderWorkCapabilities.model_validate(
        {
            "schema_version": "3.0.0",
            "provider_name": "volleyball-analysis-engine",
            "provider_build_id": settings.provider_build_id,
            "work_capabilities": work_capabilities,
        }
    )


def _analysis_job(
    context: ProviderWorkContext,
    request: ProviderAnalysisJobRequest,
) -> AIJobRequest:
    clips = [
        artifact for artifact in context.work.input_artifacts if artifact.kind == "CANONICAL_CLIP"
    ]
    if len(clips) != 1:
        message = "Provider Work analysis requires exactly one CANONICAL_CLIP artifact"
        raise ValueError(message)
    artifact = clips[0]
    return AIJobRequest.model_validate(
        {
            "schema_version": "3.0.0",
            "ai_job_id": request.ai_job_id,
            "rally_submission_id": request.rally_submission_id,
            "rally_id": request.rally_id,
            "match_id": request.match_id,
            "annotation_revision": request.annotation_revision,
            "clip": {
                "clip_asset_id": request.clip.clip_asset_id,
                "download_url": artifact.download_url,
                "download_url_expires_at": artifact.download_url_expires_at,
                "sha256": artifact.sha256,
                "byte_length": artifact.byte_length,
                "content_type": artifact.content_type,
                "video": request.clip.video.model_dump(mode="json"),
            },
            "key_points": [point.model_dump(mode="json") for point in request.key_points],
            "boundaries": [boundary.model_dump(mode="json") for boundary in request.boundaries],
            # Internal compatibility only. ProviderAnalysisJobRequest has no ReID module.
            "analysis_plan": {
                "mode": "full",
                "modules": {
                    "court": "run",
                    "tracking": "run",
                    "reid": "run",
                    "contacts": "run",
                },
                "source_analysis_data": None,
                "preserve_manual_corrections": True,
            },
            "outcome": request.outcome.model_dump(mode="json"),
            "callback": {
                "url": context.work.callback.url,
                "token": context.work.callback.token,
                "expires_at": context.work.callback.expires_at,
            },
        }
    )


async def run_provider_work_worker(settings: Settings) -> None:
    """Run the v2 base-analysis handler with multi-artifact completion."""
    pipeline = build_pipeline(settings) if settings.role != "helpers" else None
    if pipeline is not None and settings.prewarm_models:
        await asyncio.to_thread(
            pipeline.prepare,
            lambda progress, stage: LOGGER.info("model prewarm %.1f%% %s", progress * 100, stage),
        )
    config_options = {
        "server_ws_url": settings.server_ws_url,
        "token": settings.token,
        "workspace": settings.workspace,
        "provider_build_id": settings.provider_build_id,
        "capabilities": provider_work_capabilities(settings),
    }
    if settings.instance_id is not None:
        suffix = "" if settings.role != "helpers" else "-helpers"
        config_options["instance_id"] = f"{settings.instance_id}{suffix}"
    client = ProviderWorkerClient(ProviderWorkerConfig(**config_options))  # type: ignore[arg-type]

    feature_nested = (
        NestedPartDescriptorExtractor(
            NestedReidPaths(
                dinov2_root=settings.dinov2_root,
                dinov2_checkpoint=settings.dinov2_checkpoint,
                kpr_python=settings.kpr_python,
                kpr_root=settings.kpr_root,
                kpr_checkpoint=settings.kpr_checkpoint,
                kpr_bridge=settings.kpr_bridge,
            ),
            device=settings.device,
            batch_size=settings.reid_feature_batch_size,
        )
        if settings.reid_feature_enabled and settings.role != "analysis"
        else None
    )
    feature_osnet = (
        SportsOsnetCropEncoder(
            smp_root=settings.smp_root,
            checkpoint=settings.osnet_checkpoint,
            device=settings.device,
        )
        if settings.reid_feature_enabled and settings.role != "analysis"
        else None
    )
    # Model instances and the X3D streamer retain mutable CUDA/runtime state.
    # Provider work may download or upload concurrently, but every model runs one job at a time.
    reid_lock = asyncio.Lock()

    async def handle_analysis(context: ProviderWorkContext) -> None:
        if pipeline is None:
            message = "analysis handler was invoked in the helper process"
            raise RuntimeError(message)
        payload = dict(context.work.request)
        court = marked_court(payload.pop("court", None))
        request = ProviderAnalysisJobRequest.model_validate(payload)
        if request.provider_job_id != context.work.provider_job_id:
            message = "provider analysis request/job ID mismatch"
            raise ValueError(message)
        clip_artifacts = [
            artifact
            for artifact in context.work.input_artifacts
            if artifact.kind == "CANONICAL_CLIP"
        ]
        if len(clip_artifacts) != 1:
            message = "Provider Work analysis requires exactly one CANONICAL_CLIP artifact"
            raise ValueError(message)
        clip_path = await context.download_artifact(
            clip_artifacts[0].artifact_id,
            filename="canonical.mp4",
        )
        incoming = _analysis_job(context, request)
        loop = asyncio.get_running_loop()

        def report(progress: float, stage: str) -> None:
            future = asyncio.run_coroutine_threadsafe(
                context.report_progress(progress, stage),
                loop,
            )
            future.result(timeout=15)

        # The pipeline lets one rally at a time into each of its models.
        result = await asyncio.to_thread(
            pipeline.analyze_provider_work,
            incoming,
            clip_path,
            report,
            context.workspace / "artifacts" if settings.write_debug_artifacts else None,
            court,
        )
        await context.complete(
            result_schema_version="1.0.0",
            artifacts=list(result.evidence.artifacts),
        )

    async def handle_reid_feature(context: ProviderWorkContext) -> None:
        if feature_nested is None or feature_osnet is None:
            message = "ReID feature handler was invoked while the capability is disabled"
            raise RuntimeError(message)
        request = ReidFeatureJobRequest.model_validate(context.work.request)
        if request.provider_job_id != context.work.provider_job_id:
            message = "provider ReID feature request/job ID mismatch"
            raise ValueError(message)

        def exactly_one(kind: str):  # noqa: ANN202
            artifacts = [item for item in context.work.input_artifacts if item.kind == kind]
            if len(artifacts) != 1:
                message = f"ReID feature work requires exactly one {kind} artifact"
                raise ValueError(message)
            return artifacts[0]

        clip_artifact = exactly_one("CANONICAL_CLIP")
        analysis_data_artifact = exactly_one("ANALYSIS_DATA")
        pose_manifest_artifact = exactly_one("PERSON_POSE_EVIDENCE_MANIFEST")
        crop_manifest_artifact = exactly_one("PLAYER_CROP_SOURCE_MANIFEST")
        analysis_manifest_artifact = context.input_artifact(request.analysis_evidence_artifact_id)
        roster_artifact = context.input_artifact(request.roster_snapshot_artifact_id)
        if analysis_manifest_artifact.kind != "ANALYSIS_EVIDENCE_MANIFEST":
            message = "analysis_evidence_artifact_id is not an analysis evidence manifest"
            raise ValueError(message)
        if roster_artifact.kind != "REID_ROSTER_SNAPSHOT":
            message = "roster_snapshot_artifact_id is not a roster snapshot"
            raise ValueError(message)
        chunk_artifacts = [
            item
            for item in context.work.input_artifacts
            if item.kind == "PERSON_POSE_EVIDENCE_CHUNK"
        ]
        await context.report_progress(0.02, "downloading_reid_evidence")
        downloads = await asyncio.gather(
            context.download_artifact(clip_artifact.artifact_id, filename="canonical.mp4"),
            context.download_artifact(
                analysis_data_artifact.artifact_id, filename="analysis-data.vad1"
            ),
            context.download_artifact(
                analysis_manifest_artifact.artifact_id, filename="analysis-evidence.json"
            ),
            context.download_artifact(
                pose_manifest_artifact.artifact_id, filename="person-pose-manifest.json"
            ),
            context.download_artifact(
                crop_manifest_artifact.artifact_id, filename="crop-source-manifest.json"
            ),
            context.download_artifact(roster_artifact.artifact_id, filename="roster-snapshot.json"),
            *[
                context.download_artifact(item.artifact_id, filename=f"pose-{index:04d}.vpe1")
                for index, item in enumerate(chunk_artifacts)
            ],
        )
        clip_path, analysis_path, analysis_manifest_path, pose_manifest_path = downloads[:4]
        crop_manifest_path, roster_path = downloads[4:6]
        chunk_paths = downloads[6:]
        pose_manifest_payload = json.loads(pose_manifest_path.read_text(encoding="utf-8"))
        chunk_bytes_by_sha = {
            artifact.sha256.lower(): path.read_bytes()
            for artifact, path in zip(chunk_artifacts, chunk_paths, strict=True)
        }
        ordered_chunks = tuple(
            chunk_bytes_by_sha[entry["artifact"]["sha256"].lower()]
            for entry in sorted(pose_manifest_payload["chunks"], key=lambda value: value["index"])
        )
        feature_inputs = ReidFeatureInputs(
            clip_path=clip_path,
            analysis_data=analysis_path.read_bytes(),
            analysis_manifest=json.loads(analysis_manifest_path.read_text(encoding="utf-8")),
            pose_manifest=pose_manifest_payload,
            crop_manifest=json.loads(crop_manifest_path.read_text(encoding="utf-8")),
            roster_snapshot=json.loads(roster_path.read_text(encoding="utf-8")),
            pose_chunks=ordered_chunks,
        )
        await context.report_progress(0.15, "extracting_reid_features_from_saved_pose")
        async with reid_lock:
            result = await asyncio.to_thread(
                build_reid_feature_artifacts,
                request=request,
                inputs=feature_inputs,
                nested=feature_nested,
                osnet=feature_osnet,
                batch_size=settings.reid_feature_batch_size,
                candidate_count=settings.reid_feature_candidate_frames,
                top_k=settings.reid_feature_selected_frames,
                min_gap=settings.reid_feature_min_frame_gap,
                use_kpr=settings.reid_kpr_enabled,
            )
        await context.report_progress(0.92, "uploading_reid_feature_evidence")
        await context.complete(result_schema_version="2.0.0", artifacts=list(result.artifacts))

    async def handle_reid_association(context: ProviderWorkContext) -> None:
        request = ReidAssociationJobRequest.model_validate(context.work.request)
        if request.provider_job_id != context.work.provider_job_id:
            message = "provider ReID association request/job ID mismatch"
            raise ValueError(message)
        feature_artifact = context.input_artifact(request.evidence_result_artifact_id)
        bank_artifact = context.input_artifact(request.bank_snapshot_artifact_id)
        roster_artifact = context.input_artifact(request.roster_snapshot_artifact_id)
        if feature_artifact.kind != "REID_FEATURE_RESULT":
            message = "evidence_result_artifact_id is not a feature result"
            raise ValueError(message)
        if bank_artifact.kind != "REID_BANK_SNAPSHOT":
            message = "bank_snapshot_artifact_id is not a bank snapshot"
            raise ValueError(message)
        if roster_artifact.kind != "REID_ROSTER_SNAPSHOT":
            message = "roster_snapshot_artifact_id is not a roster snapshot"
            raise ValueError(message)
        descriptor_artifacts = [
            item for item in context.work.input_artifacts if item.kind == "REID_DESCRIPTOR_BUNDLE"
        ]
        await context.report_progress(0.05, "downloading_association_evidence")
        downloads = await asyncio.gather(
            context.download_artifact(feature_artifact.artifact_id, filename="feature-result.json"),
            context.download_artifact(bank_artifact.artifact_id, filename="bank-snapshot.json"),
            context.download_artifact(roster_artifact.artifact_id, filename="roster-snapshot.json"),
            *[
                context.download_artifact(
                    item.artifact_id, filename=f"descriptor-{index:04d}.f32le"
                )
                for index, item in enumerate(descriptor_artifacts)
            ],
        )
        feature_payload = json.loads(downloads[0].read_text(encoding="utf-8"))
        bank_payload = json.loads(downloads[1].read_text(encoding="utf-8"))
        descriptor_bytes = {
            artifact.artifact_id: path.read_bytes()
            for artifact, path in zip(descriptor_artifacts, downloads[3:], strict=True)
        }
        current_reference = feature_payload.get("descriptor_artifact", {})
        current_sha = str(current_reference.get("sha256", "")).lower()
        current_artifact = next(
            (item for item in descriptor_artifacts if item.sha256.lower() == current_sha),
            None,
        )
        if current_artifact is None:
            message = "current feature descriptor bundle is absent from association inputs"
            raise ValueError(message)
        current_descriptors = descriptor_bytes.pop(current_artifact.artifact_id)
        bank_descriptor_bytes = match_bank_descriptor_artifacts(
            bank_payload,
            [
                (item.artifact_id, item.sha256.lower(), descriptor_bytes[item.artifact_id])
                for item in descriptor_artifacts
                if item.artifact_id != current_artifact.artifact_id
            ],
        )
        await context.report_progress(0.35, "scoring_versioned_reid_association")
        result = await asyncio.to_thread(
            build_reid_association_artifacts,
            request=request,
            inputs=ReidAssociationInputs(
                feature_result=feature_payload,
                current_descriptors=current_descriptors,
                bank_snapshot=bank_payload,
                roster_snapshot=json.loads(downloads[2].read_text(encoding="utf-8")),
                bank_descriptor_artifacts=bank_descriptor_bytes,
            ),
        )
        await context.complete(result_schema_version="2.0.0", artifacts=list(result.artifacts))

    async def handle_identity_preview(context: ProviderWorkContext) -> None:
        request = IdentityPreviewJobRequest.model_validate(context.work.request)
        if request.provider_job_id != context.work.provider_job_id:
            message = "provider identity preview request/job ID mismatch"
            raise ValueError(message)
        clip_artifacts = [
            item for item in context.work.input_artifacts if item.kind == "CANONICAL_CLIP"
        ]
        if len(clip_artifacts) != 1:
            message = "identity preview work requires exactly one CANONICAL_CLIP artifact"
            raise ValueError(message)
        crop_artifact = context.input_artifact(request.crop_source_manifest_artifact_id)
        pose_artifact = context.input_artifact(request.pose_manifest_artifact_id)
        if crop_artifact.kind != "PLAYER_CROP_SOURCE_MANIFEST":
            message = "crop_source_manifest_artifact_id is not a crop source manifest"
            raise ValueError(message)
        if pose_artifact.kind != "PERSON_POSE_EVIDENCE_MANIFEST":
            message = "pose_manifest_artifact_id is not a person pose manifest"
            raise ValueError(message)
        chunk_artifacts = [
            item
            for item in context.work.input_artifacts
            if item.kind == "PERSON_POSE_EVIDENCE_CHUNK"
        ]
        await context.report_progress(0.05, "downloading_saved_pose_for_preview")
        downloads = await asyncio.gather(
            context.download_artifact(clip_artifacts[0].artifact_id, filename="canonical.mp4"),
            context.download_artifact(crop_artifact.artifact_id, filename="crop-source.json"),
            context.download_artifact(pose_artifact.artifact_id, filename="pose-manifest.json"),
            *[
                context.download_artifact(item.artifact_id, filename=f"pose-{index:04d}.vpe1")
                for index, item in enumerate(chunk_artifacts)
            ],
        )
        pose_payload = json.loads(downloads[2].read_text(encoding="utf-8"))
        chunk_bytes_by_sha = {
            artifact.sha256.lower(): path.read_bytes()
            for artifact, path in zip(chunk_artifacts, downloads[3:], strict=True)
        }
        ordered_chunks = tuple(
            chunk_bytes_by_sha[entry["artifact"]["sha256"].lower()]
            for entry in sorted(pose_payload["chunks"], key=lambda value: value["index"])
        )
        await context.report_progress(0.35, "rendering_identity_preview_from_saved_pose")
        result = await asyncio.to_thread(
            build_identity_preview_artifacts,
            request=request,
            inputs=IdentityPreviewInputs(
                clip_path=downloads[0],
                crop_manifest=json.loads(downloads[1].read_text(encoding="utf-8")),
                pose_manifest=pose_payload,
                pose_chunks=ordered_chunks,
            ),
        )
        await context.complete(result_schema_version="1.0.0", artifacts=list(result.artifacts))

    scan_runner = (
        # Five pictures a second need no speed, but the memory of the card is shared.
        _perframe_runner(settings, fast=False)
        if settings.rally_scan_enabled and settings.role != "analysis"
        else None
    )
    if scan_runner is not None:
        scan_runner.validate_assets()
    rally_scanner = RallyScanner(scan_runner) if scan_runner is not None else None
    court_finder = CourtFinder(scan_runner, FixedCourtLibrary.load(settings.fixed_court_root))

    async def handle_rally_scan(context: ProviderWorkContext) -> None:
        if rally_scanner is None:
            message = "rally scan handler was invoked while the capability is disabled"
            raise RuntimeError(message)
        request = RallyScanJobRequest.model_validate(context.work.request)
        if request.provider_job_id != context.work.provider_job_id:
            message = "provider rally scan request/job ID mismatch"
            raise ValueError(message)
        finding = request.recipe_namespace == COURT_FIND_RECIPE
        if not finding and request.recipe_namespace != RALLY_SCAN_RECIPE:
            message = f"unsupported rally scan recipe {request.recipe_namespace}"
            raise ValueError(message)
        await context.report_progress(0.01, "downloading_rally_scan_media")
        init_bytes: dict[str, bytes] = {}
        sources: list[SourceSegment] = []
        for segment in request.segments:
            start_us, end_us = int(segment.capture_start_us), int(segment.capture_end_us)
            key = context.input_artifact(segment.media_artifact_id).sha256
            if not finding and rally_scanner.has_seen(key, start_us):
                sources.append(SourceSegment(None, start_us, end_us, key))
                continue
            media = await context.download_artifact(
                segment.media_artifact_id, filename=f"media-{segment.ordinal:04d}.bin"
            )
            initial = b""
            if segment.init_artifact_id is not None:
                if segment.init_artifact_id not in init_bytes:
                    path = await context.download_artifact(
                        segment.init_artifact_id, filename=f"init-{len(init_bytes):04d}.bin"
                    )
                    init_bytes[segment.init_artifact_id] = path.read_bytes()
                initial = init_bytes[segment.init_artifact_id]
            # An fMP4 fragment is only decodable behind its initialization segment.
            playable = media.with_name(f"scan-{segment.ordinal:04d}.mp4")
            await asyncio.to_thread(playable.write_bytes, initial + media.read_bytes())
            media.unlink()
            sources.append(SourceSegment(playable, start_us, end_us, key))
        loop = asyncio.get_running_loop()

        def report(progress: float, stage: str) -> None:
            asyncio.run_coroutine_threadsafe(context.report_progress(progress, stage), loop).result(
                timeout=15
            )

        if finding:
            found = await asyncio.to_thread(court_finder.find, sources, int(request.core_start_us))
            await context.complete(
                result_schema_version="1.0.0",
                artifacts=[build_court_artifact(request, found)],
            )
            return

        # A match that is followed live cannot wait for a whole rally analysis. The scan is small
        # and has its own copy of the model, so both run side by side.
        rallies = await asyncio.to_thread(rally_scanner.scan, sources, report)
        await context.complete(
            result_schema_version="1.0.0",
            artifacts=[build_rally_scan_artifact(request, rallies)],
        )

    handlers: dict[ProviderWorkKind, ProviderWorkHandler] = {"ANALYSIS": handle_analysis}
    if rally_scanner is not None:
        handlers["RALLY_SCAN"] = handle_rally_scan
    if settings.reid_feature_enabled:
        handlers["REID_FEATURE_EXTRACTION"] = handle_reid_feature
    if settings.reid_association_enabled:
        handlers["REID_ASSOCIATION"] = handle_reid_association
    if settings.identity_preview_enabled:
        handlers["IDENTITY_PREVIEW_GENERATION"] = handle_identity_preview
    offered = {item.work_kind for item in config_options["capabilities"].work_capabilities}  # type: ignore[union-attr]
    if not settings.write_debug_artifacts:
        handlers = {kind: tidied(work) for kind, work in handlers.items()}
        await asyncio.to_thread(remove_forgotten, settings.workspace, time.time())
    await client.run_forever({kind: work for kind, work in handlers.items() if kind in offered})


async def run_worker(settings: Settings) -> None:
    """Connect forever and accept only versioned Provider Work leases."""
    settings.validate_online()
    helpers = (
        settings.rally_scan_enabled
        or settings.reid_feature_enabled
        or settings.reid_association_enabled
        or settings.identity_preview_enabled
    )
    if settings.role == "all" and helpers:
        await run_split_workers(settings)
        return
    await run_provider_work_worker(settings)


async def run_split_workers(settings: Settings) -> None:
    """Run the analysis here and everything beside it in a second process."""
    child = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "volleyball_analysis_engine",
        "worker",
        env={**os.environ, "VOLLYAI_ROLE": "helpers"},
    )
    own = asyncio.create_task(
        run_provider_work_worker(settings.model_copy(update={"role": "analysis"}))
    )
    other = asyncio.create_task(child.wait())
    try:
        # Without one of the two the engine is only half there: end both, the host starts it again.
        await asyncio.wait({own, other}, return_when=asyncio.FIRST_COMPLETED)
        if own.done():
            own.result()
        else:
            message = f"the helper process ended with code {child.returncode}"
            raise RuntimeError(message)
    finally:
        own.cancel()
        if child.returncode is None:
            child.terminate()
            await child.wait()


def _perframe_runner(settings: Settings, *, fast: bool = True) -> PerframeRunner:
    return PerframeRunner(
        settings.perframe_root,
        device=settings.device,
        batch_size=settings.perframe_batch_size,
        accelerator=settings.perframe_accelerator if fast else None,
    )


def build_pipeline(settings: Settings) -> AnalysisPipeline:
    """Build the single model pipeline shared by online and offline entrypoints."""
    court_library = FixedCourtLibrary.load(settings.fixed_court_root)
    if settings.analysis_model in {"perframe", "unified"}:
        detector: PerframeObservationProvider | UnifiedObservationProvider
        if settings.analysis_model == "perframe":
            runner = _perframe_runner(settings)
            detector = PerframeObservationProvider(
                runner, motion_recorder(runner, settings.motion_spool)
            )
        else:
            detector = UnifiedObservationProvider(
                UnifiedPerception(
                    settings.rally_scan_root,
                    device=settings.device,
                    batch_size=settings.unified_batch_size,
                ),
                smp_root=settings.smp_root,
                osnet_checkpoint=settings.osnet_checkpoint,
                device=settings.device,
                detector_threshold=settings.detector_threshold,
                warmup=settings.multitask_warmup,
                local_tracker=settings.local_tracker,
                local_sam3_enabled=settings.local_sam3_enabled,
                local_sam3_python=settings.local_sam3_python,
                local_sam3_bridge=settings.local_sam3_bridge,
                local_sam3_timeout_seconds=settings.local_sam3_timeout_seconds,
                pose_keypoint_confidence=settings.multitask_pose_keypoint_confidence,
                pose_minimum_keypoints=settings.multitask_pose_minimum_keypoints,
                court_library=court_library,
            )
        mono = (
            MonoBall(settings.mono_root, device=settings.device) if settings.mono_enabled else None
        )
        if mono is not None:
            mono.validate_assets()
        numbers = (
            JerseyNumberFinder(settings.number_reader_weights, device=settings.device)
            if settings.number_reader_weights.is_file()
            else None
        )
        return AnalysisPipeline(detector, PipelineConfig(), mono, numbers)
    provider = VolleyballMultitaskObservationProvider(
        sdk_root=settings.multitask_sdk_root,
        checkpoint=settings.multitask_checkpoint,
        config=settings.multitask_config,
        smp_root=settings.smp_root,
        osnet_checkpoint=settings.osnet_checkpoint,
        device=settings.device,
        detector_threshold=settings.detector_threshold,
        batch_size=settings.multitask_batch_size,
        reid_every=settings.reid_every,
        fp16=settings.multitask_fp16,
        warmup=settings.multitask_warmup,
        local_tracker=(
            "deep_eiou" if settings.local_tracker == "model" else settings.local_tracker
        ),
        local_sam3_enabled=settings.local_sam3_enabled,
        local_sam3_python=settings.local_sam3_python,
        local_sam3_bridge=settings.local_sam3_bridge,
        local_sam3_timeout_seconds=settings.local_sam3_timeout_seconds,
        pose_keypoint_confidence=settings.multitask_pose_keypoint_confidence,
        pose_minimum_keypoints=settings.multitask_pose_minimum_keypoints,
        court_library=court_library,
    )
    return AnalysisPipeline(provider, PipelineConfig())
