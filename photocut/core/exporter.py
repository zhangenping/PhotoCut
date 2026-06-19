from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from photocut.core.cropper import crop_region
from photocut.core.importer import load_image
from photocut.core.inpaint import InpaintMethod, estimate_mask_warnings, repair_project_background
from photocut.core.mask_storage import load_matting_mask
from photocut.core.matting import apply_region_matting
from photocut.core.postprocess import add_padding, trim_transparent
from photocut.models.project import Project, Region


SAFE_NAME_RE = re.compile(r"^[a-z0-9_]+$")


@dataclass
class ExportResult:
    region_id: str
    files: list[Path]
    width: int
    height: int
    trimmed: bool


@dataclass
class ExportSummary:
    manifest_path: Path
    results: list[ExportResult]
    warnings: list[str]


def _asset_subfolder(region: Region, default_module: str) -> str:
    if region.subfolder:
        return region.subfolder.strip("/\\")
    for tag in region.tags:
        if tag in ("lobby", "room", "common", "shop", "dialog"):
            return tag
    return default_module


def _file_name(region: Region, state: str) -> str:
    base = region.name.strip().lower().replace(" ", "_")
    if not SAFE_NAME_RE.match(base):
        base = re.sub(r"[^a-z0-9_]+", "_", base).strip("_") or region.id
    if state != "normal" and len(region.export.states) > 1:
        return f"{base}_{state}.png"
    return f"{base}.png"


def _load_previous_manifest(out_dir: Path) -> dict:
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.is_file():
        return {}
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _resolve_export_path(
    region: Region,
    state: str,
    subfolder: str,
    previous_manifest: dict,
) -> tuple[str, str]:
    for asset in previous_manifest.get("assets", []):
        if asset.get("id") != region.id:
            continue
        asset_state = asset.get("state", "normal")
        if asset_state != state:
            continue
        rel_path = str(asset["file"]).replace("\\", "/")
        return rel_path, Path(rel_path).name

    file_name = _file_name(region, state)
    rel_path = f"{subfolder}/{file_name}".replace("\\", "/")
    return rel_path, file_name


def export_project(
    project: Project,
    out_dir: Path,
    *,
    copy_project: bool = True,
    repair_background: bool | None = None,
    inpaint_method: InpaintMethod | None = None,
) -> ExportSummary:
    if project.source is None:
        raise ValueError("Project has no source image")

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    source_path = project.resolve_source_path()
    source_image = load_image(source_path)
    matting_ref = project.prepare_auto_matting(source_image)
    default_module = project.meta.module or "common"

    manifest_assets: list[dict] = []
    results: list[ExportResult] = []
    used_files: set[str] = set()
    previous_manifest = _load_previous_manifest(out_dir)

    for region in project.active_regions():
        cropped = crop_region(source_image, region.bounds)
        manual_mask = None
        if region.matting_mask_path and project.project_dir:
            mask_file = project.project_dir / region.matting_mask_path.replace("\\", "/")
            manual_mask = load_matting_mask(
                mask_file,
                (region.bounds.w, region.bounds.h),
            )
        cropped = apply_region_matting(
            cropped,
            region,
            matting_ref,
            manual_removal_mask=manual_mask,
        )

        trimmed = False
        if region.export.trim_alpha:
            before = cropped.size
            cropped = trim_transparent(cropped)
            trimmed = cropped.size != before

        cropped = add_padding(cropped, region.export.padding)
        subfolder = _asset_subfolder(region, default_module)
        target_dir = out_dir / subfolder
        target_dir.mkdir(parents=True, exist_ok=True)

        exported_files: list[Path] = []
        for state in region.export.states:
            rel_path, file_name = _resolve_export_path(
                region,
                state,
                subfolder,
                previous_manifest,
            )
            if rel_path in used_files:
                raise ValueError(f"Duplicate export path: {rel_path}")
            used_files.add(rel_path)

            file_path = target_dir / file_name
            cropped.save(file_path, format="PNG")
            exported_files.append(file_path)

            asset_entry: dict = {
                "id": region.id,
                "file": rel_path,
                "width": cropped.size[0],
                "height": cropped.size[1],
                "sourceBounds": region.bounds.to_dict(),
                "trimmed": trimmed,
                "matting": region.export.matting,
                "ninePatch": region.nine_patch.to_dict() if region.nine_patch else None,
                "tags": list(region.tags),
            }
            if state != "normal":
                asset_entry["state"] = state
            manifest_assets.append(asset_entry)

        results.append(
            ExportResult(
                region_id=region.id,
                files=exported_files,
                width=cropped.size[0],
                height=cropped.size[1],
                trimmed=trimmed,
            )
        )

    logical_width = project.meta.design_width
    if logical_width <= 0 and project.source:
        logical_width = project.source.width // max(1, project.meta.source_pixel_ratio)

    do_repair = project.meta.repair_background if repair_background is None else repair_background
    background_entry: dict | None = None
    export_warnings: list[str] = []
    if do_repair and project.active_regions():
        export_warnings.extend(
            estimate_mask_warnings(
                source_image,
                project.active_regions(),
                mask_mode=(
                    project.meta.repair_mask_mode
                    if project.meta.repair_mask_mode in ("bounds", "alpha")
                    else "bounds"
                ),  # type: ignore[arg-type]
            )
        )

        method: InpaintMethod = "hybrid"
        if inpaint_method in ("opencv", "lama", "hybrid"):
            method = inpaint_method
        elif project.meta.inpaint_method in ("opencv", "lama", "hybrid"):
            method = project.meta.inpaint_method  # type: ignore[assignment]

        repaired, removal_mask = repair_project_background(
            project,
            source_image,
            method=method,
        )
        bg_module = default_module
        bg_dir = out_dir / bg_module
        bg_dir.mkdir(parents=True, exist_ok=True)
        bg_name = f"{bg_module}_bg_repaired.png"
        mask_name = f"{bg_module}_bg_removal_mask.png"
        bg_path = bg_dir / bg_name
        mask_path = bg_dir / mask_name
        repaired.save(bg_path, format="PNG")
        removal_mask.save(mask_path, format="PNG")
        background_entry = {
            "file": f"{bg_module}/{bg_name}".replace("\\", "/"),
            "maskFile": f"{bg_module}/{mask_name}".replace("\\", "/"),
            "width": repaired.size[0],
            "height": repaired.size[1],
            "inpaintMethod": method,
            "repairMaskMode": project.meta.repair_mask_mode,
            "repairPatchMode": project.meta.repair_patch_mode,
            "aiBeautify": project.meta.ai_beautify,
            "beautifyStrength": project.meta.beautify_strength,
            "description": "主界面去除已切 icon 后的智能修复背景",
        }

    manifest = {
        "version": "1.0",
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "source": project.source.path,
        "sourceHash": project.source.hash,
        "designWidth": logical_width,
        "sourcePixelRatio": project.meta.source_pixel_ratio,
        "logicalWidth": (
            project.source.width // max(1, project.meta.source_pixel_ratio)
            if project.source
            else logical_width
        ),
        "assets": manifest_assets,
    }
    if background_entry:
        manifest["background"] = background_entry
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if copy_project and project.project_dir:
        meta_dir = out_dir / "meta"
        meta_dir.mkdir(exist_ok=True)
        shutil.copy2(project.project_dir / "project.json", meta_dir / "project.json")
        try:
            shutil.copy2(source_path, meta_dir / "source_ref.png")
        except OSError:
            pass

    return ExportSummary(
        manifest_path=manifest_path,
        results=results,
        warnings=export_warnings,
    )
