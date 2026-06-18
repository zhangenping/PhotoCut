from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image

from photocut.models.project import Project, ProjectMeta, SourceInfo


SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def load_image(path: Path) -> Image.Image:
    path = Path(path)
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported image format: {path.suffix}")
    image = Image.open(path)
    return image.convert("RGBA")


def import_source(path: Path) -> tuple[Image.Image, SourceInfo]:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    image = load_image(path)
    width, height = image.size
    return image, SourceInfo(
        path=path.name,
        width=width,
        height=height,
        hash=file_sha256(path),
    )


def create_project(
    source_path: Path,
    out_dir: Path,
    module: str = "common",
    notes: str = "",
) -> Project:
    source_path = Path(source_path).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    screenshots_dir = out_dir / "screenshots"
    screenshots_dir.mkdir(exist_ok=True)
    dest = screenshots_dir / source_path.name
    if not dest.exists() or file_sha256(dest) != file_sha256(source_path):
        dest.write_bytes(source_path.read_bytes())

    image = load_image(dest)
    width, height = image.size
    source = SourceInfo(
        path=f"screenshots/{dest.name}",
        width=width,
        height=height,
        hash=file_sha256(dest),
    )
    project = Project(
        source=source,
        meta=ProjectMeta(
            design_width=width,
            module=module,
            notes=notes,
            source_pixel_ratio=1,
        ),
        project_dir=out_dir,
    )
    project.save()
    return project


def verify_source_hash(project: Project, source_path: Path) -> bool:
    current = file_sha256(source_path)
    return project.source is not None and project.source.hash == current
