from __future__ import annotations

import argparse
import sys
from pathlib import Path

from photocut import __version__
from photocut.core.detector import (
    DetectionConfig,
    apply_reference_detection,
    apply_smart_regions,
    detect_from_reference,
    detect_icon_regions,
)
from photocut.core.exporter import export_project
from photocut.core.importer import create_project, load_image
from photocut.core.validator import validate_output
from photocut.gui.app import run_gui
from photocut.models.project import Project


def cmd_init(args: argparse.Namespace) -> int:
    source = Path(args.source)
    out_dir = Path(args.out)
    project = create_project(
        source,
        out_dir,
        module=args.module,
        notes=args.notes or "",
    )
    print(f"Project created: {out_dir / 'project.json'}")
    print(f"Source: {project.source.width}x{project.source.height} ({project.source.path})")
    return 0


def cmd_annotate(args: argparse.Namespace) -> int:
    project_dir: Path | None = None
    if args.project:
        project_dir = Path(args.project)
        if not (project_dir / "project.json").is_file():
            print(f"Error: not a project directory: {project_dir}", file=sys.stderr)
            return 1
    return run_gui(project_dir)


def cmd_detect(args: argparse.Namespace) -> int:
    project_dir = Path(args.project)
    project = Project.load(project_dir)
    image = load_image(project.resolve_source_path())
    module = project.meta.module or "common"
    size_mode = args.size or project.meta.icon_size_mode
    config = DetectionConfig(size_mode=size_mode)

    if args.reference:
        reference = project.get_region(args.reference)
        if not reference:
            print(f"Error: region not found: {args.reference}", file=sys.stderr)
            return 1
        detected = detect_from_reference(image, reference, module=module, config=config)
        project.regions = apply_reference_detection(project.regions, args.reference, detected)
        project.prepare_auto_matting(image)
    else:
        detected = detect_icon_regions(image, module=module, config=config)
        project.regions = apply_smart_regions(
            project.regions,
            detected,
            replace_suggested=not args.append,
        )
        project.prepare_auto_matting(image)

    if args.repair_bg:
        project.meta.repair_background = True
    project.save()
    print(f"Detected {len(detected)} region(s)")
    for region in detected:
        b = region.bounds
        print(f"  {region.name}: {b.w}x{b.h} @ ({b.x}, {b.y})")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    project_dir = Path(args.project)
    out_dir = Path(args.out) if args.out else project_dir / "output"
    project = Project.load(project_dir)
    if args.no_beautify:
        project.meta.ai_beautify = False
    summary = export_project(
        project,
        out_dir,
        copy_project=not args.no_meta,
        repair_background=args.repair_bg or None,
        inpaint_method=args.inpaint,
    )
    print(f"Exported {len(summary.results)} region(s) to {out_dir}")
    print(f"Manifest: {summary.manifest_path}")
    if args.repair_bg or project.meta.repair_background:
        print("Background repair: enabled")
    for warning in summary.warnings:
        print(f"WARNING: {warning}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    out_dir = Path(args.output)
    project = None
    if args.project:
        project = Project.load(Path(args.project))
    report = validate_output(out_dir, project)

    for issue in report.warnings:
        prefix = f"[{issue.asset}] " if issue.asset else ""
        print(f"WARNING: {prefix}{issue.message}")

    for issue in report.errors:
        prefix = f"[{issue.asset}] " if issue.asset else ""
        print(f"ERROR: {prefix}{issue.message}", file=sys.stderr)

    if report.ok:
        print("Validation passed.")
        return 0
    print("Validation failed.", file=sys.stderr)
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="photocut",
        description="Extract UI icons from screenshots",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)

    init_p = sub.add_parser("init", help="Create a new project from a screenshot")
    init_p.add_argument("--source", "-s", required=True, help="Screenshot image path")
    init_p.add_argument("--out", "-o", required=True, help="Project output directory")
    init_p.add_argument("--module", "-m", default="common", help="Default module name")
    init_p.add_argument("--notes", default="", help="Project notes")
    init_p.set_defaults(func=cmd_init)

    annotate_p = sub.add_parser("annotate", help="Open annotation GUI")
    annotate_p.add_argument(
        "project",
        nargs="?",
        default=None,
        help="Project directory (optional; open empty GUI if omitted)",
    )
    annotate_p.set_defaults(func=cmd_annotate)

    detect_p = sub.add_parser("detect", help="Auto-detect icon regions")
    detect_p.add_argument("project", help="Project directory")
    detect_p.add_argument("--reference", "-r", help="Use this region id as sample")
    detect_p.add_argument("--size", choices=["auto", "80", "100", "128"], help="Icon size preset")
    detect_p.add_argument("--append", action="store_true", help="Keep existing suggested regions")
    detect_p.add_argument("--repair-bg", action="store_true", help="Enable background repair on export")
    detect_p.set_defaults(func=cmd_detect)

    export_p = sub.add_parser("export", help="Export cropped PNG assets")
    export_p.add_argument("project", help="Project directory")
    export_p.add_argument("--out", "-o", help="Output directory (default: <project>/output)")
    export_p.add_argument("--no-meta", action="store_true", help="Skip copying project to meta/")
    export_p.add_argument(
        "--repair-bg",
        action="store_true",
        help="Generate inpainted full-screen background with icons removed",
    )
    export_p.add_argument(
        "--inpaint",
        choices=["opencv", "lama", "hybrid"],
        default=None,
        help="Inpaint algorithm for --repair-bg (default: hybrid)",
    )
    export_p.add_argument(
        "--no-beautify",
        action="store_true",
        help="Disable AI beautify pass on repaired background",
    )
    export_p.set_defaults(func=cmd_export)

    validate_p = sub.add_parser("validate", help="Validate exported output")
    validate_p.add_argument("output", help="Export output directory")
    validate_p.add_argument("--project", "-p", help="Optional project for cross-check")
    validate_p.set_defaults(func=cmd_validate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
