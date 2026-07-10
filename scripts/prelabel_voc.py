#!/usr/bin/env python3
"""Batch pre-label images with a local LocateAnything-3B model as Pascal VOC XML.

python scripts/prelabel_voc.py /path/to/dataset_root \
  --prompt "person, car, dog" \
  --image_folder images \
  --output_folder Annotations
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, ElementTree, indent

from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from tasks import TASKS, build_prompt, parse_output  # noqa: E402
from worker import RealEngine  # noqa: E402


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
DEFAULT_MODEL_PATH = Path("/hrmiao/locate_anything_model")


def progress_bar(items: list[tuple[Path, Path]], enabled: bool):  # noqa: ANN201
    if not enabled:
        return items
    try:
        from tqdm import tqdm

        return tqdm(items, total=len(items), unit="img", desc="Prelabeling")
    except ImportError:
        print("Install tqdm for a progress bar: pip install tqdm", file=sys.stderr)
        return items


def progress_write(message: str) -> None:
    try:
        from tqdm import tqdm

        tqdm.write(message)
    except ImportError:
        print(message)


def find_image_dirs(root: Path, image_folder: str) -> list[Path]:
    dirs = [p for p in root.rglob(image_folder) if p.is_dir() and p.name == image_folder]
    if root.name == image_folder:
        dirs.append(root)
    return sorted(set(dirs))


def iter_images(path: Path, recursive: bool) -> list[Path]:
    if path.is_file():
        return [path] if path.suffix.lower() in IMAGE_EXTS else []
    pattern = "**/*" if recursive else "*"
    return sorted(p for p in path.glob(pattern) if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def collect_jobs(
    root: Path,
    image_folder: str,
    output_folder: str,
    recursive_images: bool,
) -> list[tuple[Path, Path]]:
    jobs: list[tuple[Path, Path]] = []
    for image_dir in find_image_dirs(root, image_folder):
        output_dir = image_dir.parent / output_folder
        for image_path in iter_images(image_dir, recursive_images):
            rel = image_path.relative_to(image_dir).with_suffix(".xml")
            jobs.append((image_path, output_dir / rel))
    return jobs


class LocalLocator:
    def __init__(self, model_path: Path, device: int):
        self.engine = RealEngine(str(model_path), device_index=device)

    def locate(self, image_path: Path, task: str, prompt: str, generation_mode: str) -> dict:
        spec = TASKS[task]
        full_prompt = build_prompt(task, prompt)
        with Image.open(image_path) as image:
            pil = image.convert("RGB")
            width, height = pil.size
            out = self.engine.predict(
                pil,
                full_prompt,
                generation_mode,
                output_type=spec.output_type,
            )

        raw = out.get("raw", "")
        parsed = parse_output(task, raw, width, height)
        parsed["raw"] = raw
        parsed["image_width"] = width
        parsed["image_height"] = height
        return parsed


def clamp_box(box: dict, width: int, height: int) -> tuple[int, int, int, int] | None:
    xmin = max(0, min(width, round(float(box["x1"]))))
    ymin = max(0, min(height, round(float(box["y1"]))))
    xmax = max(0, min(width, round(float(box["x2"]))))
    ymax = max(0, min(height, round(float(box["y2"]))))
    if xmax <= xmin or ymax <= ymin:
        return None
    return xmin, ymin, xmax, ymax


def fallback_label(prompt: str) -> str:
    labels = [part.strip() for part in prompt.split(",") if part.strip()]
    return labels[0] if len(labels) == 1 else "object"


def voc_tree(image_path: Path, result: dict, default_label: str) -> ElementTree:
    width = int(result["image_width"])
    height = int(result["image_height"])

    root = Element("annotation")
    SubElement(root, "folder").text = image_path.parent.name
    SubElement(root, "filename").text = image_path.name
    SubElement(root, "path").text = str(image_path)

    source = SubElement(root, "source")
    SubElement(source, "database").text = "LocateAnything-3B prelabel"

    size = SubElement(root, "size")
    SubElement(size, "width").text = str(width)
    SubElement(size, "height").text = str(height)
    SubElement(size, "depth").text = "3"
    SubElement(root, "segmented").text = "0"

    for box in result.get("boxes", []):
        clipped = clamp_box(box, width, height)
        if clipped is None:
            continue
        xmin, ymin, xmax, ymax = clipped
        label = (box.get("label") or default_label).strip() or "object"

        obj = SubElement(root, "object")
        SubElement(obj, "name").text = label
        SubElement(obj, "pose").text = "Unspecified"
        SubElement(obj, "truncated").text = "0"
        SubElement(obj, "difficult").text = "0"
        bndbox = SubElement(obj, "bndbox")
        SubElement(bndbox, "xmin").text = str(xmin)
        SubElement(bndbox, "ymin").text = str(ymin)
        SubElement(bndbox, "xmax").text = str(xmax)
        SubElement(bndbox, "ymax").text = str(ymax)

    indent(root, space="  ")
    return ElementTree(root)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Pascal VOC XML pre-labels with a local LocateAnything-3B model."
    )
    parser.add_argument("input", type=Path, help="Dataset root directory.")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Local model directory. Default: {DEFAULT_MODEL_PATH}",
    )
    parser.add_argument("--device", type=int, default=0, help="CUDA device index. Default: 0.")
    parser.add_argument("--prompt", default="", help="Detection categories, e.g. 'person, car'.")
    parser.add_argument("--task", default="detect", help="LocateAnything task. Use 'detect' for labels.")
    parser.add_argument(
        "--mode", default="hybrid", choices=("fast", "hybrid", "slow"), help="Generation mode."
    )
    parser.add_argument(
        "--image_folder",
        default="images",
        help="Image folder name to find recursively under input root. Default: images.",
    )
    parser.add_argument(
        "--output_folder",
        default="Annotations",
        help="Output folder name created next to each image folder. Default: Annotations.",
    )
    parser.add_argument(
        "--output-dir",
        dest="legacy_output_dir",
        type=Path,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Also recurse inside each matched image folder.",
    )
    parser.add_argument("--no-progress", action="store_true", help="Disable progress bar.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing XML files.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = args.input.resolve()
    if not input_path.is_dir():
        print(f"Input must be a dataset root directory: {input_path}", file=sys.stderr)
        return 2
    if args.legacy_output_dir is not None:
        print(
            "--output-dir is deprecated. Use --output_folder with a folder name instead.",
            file=sys.stderr,
        )
        output_folder = args.legacy_output_dir.name
    else:
        output_folder = args.output_folder
    jobs = collect_jobs(input_path, args.image_folder, output_folder, args.recursive)
    if not jobs:
        print(
            f"No supported images found in folders named {args.image_folder!r} under {input_path}",
            file=sys.stderr,
        )
        return 2
    if args.task not in TASKS:
        print(f"Unknown task: {args.task}", file=sys.stderr)
        print(f"Available tasks: {', '.join(TASKS)}", file=sys.stderr)
        return 2
    if TASKS[args.task].input_kind != "none" and not args.prompt.strip():
        print(f"--prompt is required for task {args.task!r}", file=sys.stderr)
        return 2
    model_path = args.model_path.expanduser().resolve()
    if not model_path.exists():
        print(f"Model path does not exist: {model_path}", file=sys.stderr)
        return 2

    default_label = fallback_label(args.prompt)
    print(f"Loading model from {model_path} on cuda:{args.device}")
    try:
        locator = LocalLocator(model_path, args.device)
    except Exception as exc:  # noqa: BLE001
        print(f"Failed to load model: {exc}", file=sys.stderr)
        return 1

    failures = 0
    skipped = 0
    written = 0
    print(f"Found {len(jobs)} images in folders named {args.image_folder!r}")
    for image_path, xml_path in progress_bar(jobs, enabled=not args.no_progress):
        if xml_path.exists() and not args.overwrite:
            skipped += 1
            continue
        try:
            result = locator.locate(image_path, args.task, args.prompt, args.mode)
            xml_path.parent.mkdir(parents=True, exist_ok=True)
            voc_tree(image_path, result, default_label).write(
                xml_path, encoding="utf-8", xml_declaration=True
            )
            written += 1
        except Exception as exc:  # noqa: BLE001
            failures += 1
            progress_write(f"failed {image_path}: {exc}")

    print(f"Done. written={written}, skipped={skipped}, failed={failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
