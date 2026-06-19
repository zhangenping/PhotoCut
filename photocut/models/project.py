from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from PIL import Image

    from photocut.core.matting import MattingReference


@dataclass
class Bounds:
    x: int
    y: int
    w: int
    h: int

    def clamp(self, max_w: int, max_h: int) -> Bounds:
        x = max(0, min(self.x, max_w - 1))
        y = max(0, min(self.y, max_h - 1))
        w = max(1, min(self.w, max_w - x))
        h = max(1, min(self.h, max_h - y))
        return Bounds(x, y, w, h)

    def to_dict(self) -> dict[str, int]:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Bounds:
        return cls(
            x=int(data["x"]),
            y=int(data["y"]),
            w=int(data["w"]),
            h=int(data["h"]),
        )


@dataclass
class NinePatch:
    left: int
    top: int
    right: int
    bottom: int

    def to_dict(self) -> dict[str, int]:
        return {
            "left": self.left,
            "top": self.top,
            "right": self.right,
            "bottom": self.bottom,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NinePatch:
        return cls(
            left=int(data["left"]),
            top=int(data["top"]),
            right=int(data["right"]),
            bottom=int(data["bottom"]),
        )


@dataclass
class ExportSettings:
    trim_alpha: bool = True
    padding: int = 0
    matting: str = "ai"
    matting_mode: str = "hybrid"
    key_color: list[int] | None = None
    tolerance: int = 32
    edge_feather: int = 1
    states: list[str] = field(default_factory=lambda: ["normal"])

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "trimAlpha": self.trim_alpha,
            "padding": self.padding,
            "matting": self.matting,
            "states": list(self.states),
        }
        if self.key_color is not None:
            result["keyColor"] = self.key_color
        if self.matting in ("ai", "colorkey"):
            result["tolerance"] = self.tolerance
        if self.matting == "ai":
            if self.matting_mode != "hybrid":
                result["mattingMode"] = self.matting_mode
            if self.edge_feather != 1:
                result["edgeFeather"] = self.edge_feather
        elif self.matting == "colorkey" and self.edge_feather != 1:
            result["edgeFeather"] = self.edge_feather
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExportSettings:
        return cls(
            trim_alpha=bool(data.get("trimAlpha", True)),
            padding=int(data.get("padding", 0)),
            matting=str(data.get("matting", "ai")),
            matting_mode=str(data.get("mattingMode", "hybrid")),
            key_color=data.get("keyColor"),
            tolerance=int(data.get("tolerance", 32)),
            edge_feather=int(data.get("edgeFeather", 1)),
            states=list(data.get("states", ["normal"])),
        )


def copy_export_settings(source: ExportSettings) -> ExportSettings:
    return ExportSettings(
        trim_alpha=source.trim_alpha,
        padding=source.padding,
        matting=source.matting,
        matting_mode=source.matting_mode,
        key_color=list(source.key_color) if source.key_color else None,
        tolerance=source.tolerance,
        edge_feather=source.edge_feather,
        states=list(source.states),
    )


@dataclass
class Region:
    id: str
    name: str
    bounds: Bounds
    tags: list[str] = field(default_factory=list)
    export: ExportSettings = field(default_factory=ExportSettings)
    nine_patch: NinePatch | None = None
    suggested: bool = False
    enabled: bool = True
    subfolder: str = ""
    matting_mask_path: str = ""
    matting_mask_manual: bool = False

    @classmethod
    def create(
        cls,
        bounds: Bounds,
        name: str = "",
        module: str = "common",
    ) -> Region:
        rid = f"region_{uuid.uuid4().hex[:8]}"
        if not name:
            name = f"{module}_icon_{rid[-4:]}"
        region = cls(id=rid, name=name, bounds=bounds)
        region.export.matting = "ai"
        return region

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "bounds": self.bounds.to_dict(),
            "tags": list(self.tags),
            "export": self.export.to_dict(),
        }
        if self.nine_patch:
            result["ninePatch"] = self.nine_patch.to_dict()
        if self.suggested:
            result["suggested"] = True
        if not self.enabled:
            result["enabled"] = False
        if self.subfolder:
            result["subfolder"] = self.subfolder
        if self.matting_mask_path:
            result["mattingMask"] = {
                "path": self.matting_mask_path,
                "manual": self.matting_mask_manual,
            }
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Region:
        nine = data.get("ninePatch")
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            bounds=Bounds.from_dict(data["bounds"]),
            tags=list(data.get("tags", [])),
            export=ExportSettings.from_dict(data.get("export", {})),
            nine_patch=NinePatch.from_dict(nine) if nine else None,
            suggested=bool(data.get("suggested", False)),
            enabled=bool(data.get("enabled", True)),
            subfolder=str(data.get("subfolder", "")),
            matting_mask_path=str(data.get("mattingMask", {}).get("path", "")),
            matting_mask_manual=bool(data.get("mattingMask", {}).get("manual", False)),
        )


@dataclass
class SourceInfo:
    path: str
    width: int
    height: int
    hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "width": self.width,
            "height": self.height,
            "hash": self.hash,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SourceInfo:
        return cls(
            path=str(data["path"]),
            width=int(data["width"]),
            height=int(data["height"]),
            hash=str(data["hash"]),
        )


@dataclass
class ProjectMeta:
    design_width: int = 0
    scale: int = 1
    module: str = "common"
    notes: str = ""
    source_pixel_ratio: int = 1
    repair_background: bool = False
    inpaint_method: str = "opencv"
    repair_mask_mode: str = "bounds"
    repair_patch_mode: bool = True
    repair_mask_erode: int = 1
    repair_blend_feather: float = 5.0
    ai_beautify: bool = True
    beautify_strength: float = 0.65
    auto_detect_on_open: bool = True
    icon_size_mode: str = "auto"

    def to_dict(self) -> dict[str, Any]:
        return {
            "designWidth": self.design_width,
            "scale": self.scale,
            "module": self.module,
            "notes": self.notes,
            "sourcePixelRatio": self.source_pixel_ratio,
            "repairBackground": self.repair_background,
            "inpaintMethod": self.inpaint_method,
            "repairMaskMode": self.repair_mask_mode,
            "repairPatchMode": self.repair_patch_mode,
            "repairMaskErode": self.repair_mask_erode,
            "repairBlendFeather": self.repair_blend_feather,
            "aiBeautify": self.ai_beautify,
            "beautifyStrength": self.beautify_strength,
            "autoDetectOnOpen": self.auto_detect_on_open,
            "iconSizeMode": self.icon_size_mode,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProjectMeta:
        return cls(
            design_width=int(data.get("designWidth", 0)),
            scale=int(data.get("scale", 1)),
            module=str(data.get("module", "common")),
            notes=str(data.get("notes", "")),
            source_pixel_ratio=int(data.get("sourcePixelRatio", 1)),
            repair_background=bool(data.get("repairBackground", False)),
            inpaint_method=str(data.get("inpaintMethod", "opencv")),
            repair_mask_mode=str(data.get("repairMaskMode", "bounds")),
            repair_patch_mode=bool(data.get("repairPatchMode", True)),
            repair_mask_erode=int(data.get("repairMaskErode", 1)),
            repair_blend_feather=float(data.get("repairBlendFeather", 5.0)),
            ai_beautify=bool(data.get("aiBeautify", True)),
            beautify_strength=float(data.get("beautifyStrength", 0.65)),
            auto_detect_on_open=bool(data.get("autoDetectOnOpen", True)),
            icon_size_mode=str(data.get("iconSizeMode", "auto")),
        )


@dataclass
class Project:
    version: str = "1.0"
    source: SourceInfo | None = None
    meta: ProjectMeta = field(default_factory=ProjectMeta)
    regions: list[Region] = field(default_factory=list)
    project_dir: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        if self.source is None:
            raise ValueError("Project source is not set")
        return {
            "version": self.version,
            "source": self.source.to_dict(),
            "meta": self.meta.to_dict(),
            "regions": [r.to_dict() for r in self.regions],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], project_dir: Path | None = None) -> Project:
        return cls(
            version=str(data.get("version", "1.0")),
            source=SourceInfo.from_dict(data["source"]),
            meta=ProjectMeta.from_dict(data.get("meta", {})),
            regions=[Region.from_dict(r) for r in data.get("regions", [])],
            project_dir=project_dir,
        )

    def save(self, path: Path | None = None) -> Path:
        if path is None:
            if self.project_dir is None:
                raise ValueError("No project path specified")
            path = self.project_dir / "project.json"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return path

    @classmethod
    def load(cls, project_dir: Path) -> Project:
        project_dir = Path(project_dir)
        project_file = project_dir / "project.json"
        if not project_file.is_file():
            raise FileNotFoundError(f"Project file not found: {project_file}")
        data = json.loads(project_file.read_text(encoding="utf-8"))
        return cls.from_dict(data, project_dir=project_dir)

    def resolve_source_path(self) -> Path:
        if self.source is None or self.project_dir is None:
            raise ValueError("Project source or directory is not set")
        source_path = Path(self.source.path)
        if source_path.is_file():
            return source_path.resolve()
        candidate = (self.project_dir / source_path).resolve()
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"Source image not found: {self.source.path}")

    def get_region(self, region_id: str) -> Region | None:
        for region in self.regions:
            if region.id == region_id:
                return region
        return None

    def active_regions(self) -> list[Region]:
        return [r for r in self.regions if r.enabled]

    def find_sample_region(self) -> Region | None:
        for region in self.regions:
            if "sample" in region.tags:
                return region
        for region in self.regions:
            if not region.suggested:
                return region
        return self.regions[0] if self.regions else None

    def sync_suggested_export_from_sample(
        self,
        sample: Region | None = None,
        *,
        matting_ref: MattingReference | None = None,
    ) -> None:
        """Copy sample export settings to all smart-detected regions."""
        from photocut.core.matting import is_auto_region

        sample = sample or self.find_sample_region()
        if sample is None:
            return
        export = copy_export_settings(sample.export)
        export.matting = "ai"
        if matting_ref is not None:
            export.key_color = list(matting_ref.background_rgb)
            export.tolerance = matting_ref.tolerance
            export.matting_mode = "hybrid"
        for region in self.regions:
            if is_auto_region(region):
                region.export = copy_export_settings(export)
                region.export.matting = "ai"

    def prepare_auto_matting(self, source_image: Image.Image) -> MattingReference | None:
        """Learn card background from sample and apply matting settings to smart regions."""
        from photocut.core.matting import MattingReference, build_matting_reference

        sample = self.find_sample_region()
        if sample is None:
            self.sync_suggested_export_from_sample()
            return None
        matting_ref = build_matting_reference(sample, source_image)
        self.sync_suggested_export_from_sample(sample, matting_ref=matting_ref)
        return matting_ref
