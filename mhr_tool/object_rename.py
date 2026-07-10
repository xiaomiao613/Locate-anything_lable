#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recursively find XML files in folders named --folder under --input, "
            "then rename matching Pascal VOC object names in place."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Root directory to scan recursively.",
    )
    parser.add_argument(
        "--folder",
        required=True,
        type=str,
        help="XML folder name to find under --input, for example: Annotations.",
    )
    parser.add_argument(
        "--name",
        required=True,
        type=str,
        help="Object name to replace. Matches the full text of <object><name>.",
    )
    parser.add_argument(
        "--rename",
        required=True,
        type=str,
        help="New object name.",
    )
    parser.add_argument(
        "--recursive-xml",
        action="store_true",
        help="Also scan subdirectories inside each matched XML folder.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable progress bar.",
    )
    return parser.parse_args()


def validate_folder_name(folder: str) -> str:
    if not folder:
        raise ValueError("--folder cannot be empty")
    if Path(folder).name != folder:
        raise ValueError("--folder must be one folder name, not a path")
    return folder


def find_xml_dirs(root: Path, folder: str) -> list[Path]:
    if root.name == folder:
        return [root]
    return sorted(p for p in root.rglob(folder) if p.is_dir() and p.name == folder)


def collect_xml_files(root: Path, folder: str, recursive_xml: bool) -> list[Path]:
    pattern = "**/*.xml" if recursive_xml else "*.xml"
    xml_files: list[Path] = []
    for xml_dir in find_xml_dirs(root, folder):
        xml_files.extend(p for p in xml_dir.glob(pattern) if p.is_file())
    return sorted(xml_files)


def progress_bar(items: list[Path], enabled: bool):  # noqa: ANN201
    if not enabled or tqdm is None:
        return items
    return tqdm(items, total=len(items), unit="xml", desc="Renaming", ascii=True, dynamic_ncols=True)


def progress_write(message: str) -> None:
    if tqdm is not None:
        tqdm.write(message)
    else:
        print(message)


def rename_objects(xml_path: Path, old_name: str, new_name: str) -> int:
    tree = ET.parse(xml_path)
    root = tree.getroot()

    changed = 0
    for obj in root.findall(".//object"):
        name = obj.find("name")
        if name is not None and (name.text or "") == old_name:
            name.text = new_name
            changed += 1

    if changed:
        try:
            ET.indent(tree, space="  ")
        except AttributeError:
            pass
        tree.write(xml_path, encoding="utf-8", xml_declaration=True)

    return changed


def main() -> int:
    args = parse_args()

    try:
        folder = validate_folder_name(args.folder)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    input_root = args.input.expanduser().resolve()
    if not input_root.is_dir():
        print(f"error: --input is not a directory: {input_root}", file=sys.stderr)
        return 2
    if not args.name:
        print("error: --name cannot be empty", file=sys.stderr)
        return 2
    if not args.rename:
        print("error: --rename cannot be empty", file=sys.stderr)
        return 2

    xml_files = collect_xml_files(input_root, folder, args.recursive_xml)
    print(f"found {len(xml_files)} xml files in folders named {folder!r}")

    failed = 0
    changed_files = 0
    changed_objects = 0

    for xml_path in progress_bar(xml_files, enabled=not args.no_progress):
        try:
            changed = rename_objects(xml_path, args.name, args.rename)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            progress_write(f"[FAILED] {xml_path}: {exc}")
            continue

        if changed:
            changed_files += 1
            changed_objects += changed

    print(
        "done: "
        f"changed_files={changed_files}, "
        f"changed_objects={changed_objects}, "
        f"unchanged_files={len(xml_files) - changed_files - failed}, "
        f"failed={failed}"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
