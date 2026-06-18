from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from photocut.core.postprocess import has_white_edge_warning
from photocut.models.project import Project


@dataclass
class ValidationIssue:
    level: str
    message: str
    asset: str | None = None


@dataclass
class ValidationReport:
    errors: list[ValidationIssue] = field(default_factory=list)
    warnings: list[ValidationIssue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def add_error(self, message: str, asset: str | None = None) -> None:
        self.errors.append(ValidationIssue("error", message, asset))

    def add_warning(self, message: str, asset: str | None = None) -> None:
        self.warnings.append(ValidationIssue("warning", message, asset))


def _count_opaque_pixels(image: Image.Image) -> int:
    alpha = np.array(image.convert("RGBA"))[..., 3]
    return int(np.sum(alpha > 1))


def validate_output(
    out_dir: Path,
    project: Project | None = None,
) -> ValidationReport:
    out_dir = Path(out_dir)
    report = ValidationReport()
    manifest_path = out_dir / "manifest.json"

    if not manifest_path.is_file():
        report.add_error(f"manifest.json not found in {out_dir}")
        return report

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assets = manifest.get("assets", [])
    if not assets:
        report.add_warning("manifest contains no assets")

    seen_files: set[str] = set()
    source_w = project.source.width if project and project.source else 0
    source_h = project.source.height if project and project.source else 0

    for asset in assets:
        rel_file = asset.get("file", "")
        if rel_file in seen_files:
            report.add_error(f"Duplicate file entry: {rel_file}", rel_file)
        seen_files.add(rel_file)

        file_path = out_dir / rel_file
        if not file_path.is_file():
            report.add_error(f"Missing asset file: {rel_file}", rel_file)
            continue

        image = Image.open(file_path)
        width, height = image.size

        if _count_opaque_pixels(image) < 4:
            report.add_error(f"Asset appears empty: {rel_file}", rel_file)

        if width < 2 or height < 2:
            report.add_warning(f"Asset very small ({width}x{height}): {rel_file}", rel_file)

        if source_w and source_h:
            if width > source_w * 0.5 or height > source_h * 0.5:
                report.add_warning(
                    f"Asset larger than 50% of source ({width}x{height}): {rel_file}",
                    rel_file,
                )

        if has_white_edge_warning(image):
            report.add_warning(f"Possible white edge (JPG artifact): {rel_file}", rel_file)

    if project:
        exportable = project.active_regions()
        if len(exportable) != len(assets):
            report.add_warning(
                f"Enabled region count ({len(exportable)}) differs from manifest assets ({len(assets)})"
            )

    return report
