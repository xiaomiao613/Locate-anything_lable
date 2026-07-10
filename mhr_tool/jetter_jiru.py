#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


DEFAULT_TXT_NAMES = [
    "jitter_evaluate_0.05.txt",
    "jitter_evaluate_0.08.txt",
    "jitter_evaluate_0.10.txt",
    "jitter_evaluate_0.12.txt",
]

JITTER_RATE_RE = re.compile(
    r"\bjitter_rate\b\s*[:=]?\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
)


@dataclass(frozen=True)
class JitterRecord:
    folder_name: str
    folder_path: Path
    values: dict[str, str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recursively find directories containing all requested jitter txt files, "
            "extract each jitter_rate value, and write a summary txt."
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
        "--txt",
        nargs="+",
        default=DEFAULT_TXT_NAMES,
        help="Jitter txt file names to find. Pass multiple names separated by spaces.",
    )
    parser.add_argument(
        "--output_txt",
        required=True,
        type=Path,
        help="Output summary txt path.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable progress bar.",
    )
    return parser.parse_args()


def validate_txt_names(names: list[str]) -> list[str]:
    valid_names: list[str] = []
    seen: set[str] = set()

    for name in names:
        clean_name = name.strip()
        if not clean_name:
            continue
        if Path(clean_name).name != clean_name or any(
            sep and sep in clean_name for sep in (os.sep, os.altsep)
        ):
            raise ValueError(f"--txt must contain file names, not paths: {clean_name!r}")
        if clean_name not in seen:
            seen.add(clean_name)
            valid_names.append(clean_name)

    if not valid_names:
        raise ValueError("--txt cannot be empty")
    return valid_names


def find_complete_dirs(root: Path, txt_names: list[str], progress_enabled: bool) -> list[Path]:
    required = set(txt_names)
    matches: list[Path] = []

    walk_iter = os.walk(root)
    if progress_enabled and tqdm is not None:
        walk_iter = tqdm(
            walk_iter,
            desc="scan dirs",
            unit="dir",
            ascii=True,
            dynamic_ncols=True,
        )

    for dirpath, dirnames, filenames in walk_iter:
        try:
            dirnames.sort()
            if required.issubset(filenames):
                matches.append(Path(dirpath))
                if progress_enabled and tqdm is not None:
                    walk_iter.set_postfix(found=len(matches))
        except OSError as exc:
            write_line(f"[scan failed] {dirpath}: {exc}")

    return sorted(matches)


def extract_jitter_rate(txt_path: Path) -> str:
    text = txt_path.read_text(encoding="utf-8", errors="replace")
    match = JITTER_RATE_RE.search(text)
    if match is None:
        raise ValueError("jitter_rate not found")
    return match.group(1)


def collect_records(dirs: list[Path], txt_names: list[str], progress_enabled: bool) -> tuple[list[JitterRecord], int]:
    records: list[JitterRecord] = []
    failed = 0

    iter_dirs = dirs
    if progress_enabled and tqdm is not None:
        iter_dirs = tqdm(
            dirs,
            total=len(dirs),
            desc="read jitter",
            unit="dir",
            ascii=True,
            dynamic_ncols=True,
        )

    for folder in iter_dirs:
        values: dict[str, str] = {}
        try:
            for txt_name in txt_names:
                values[txt_name] = extract_jitter_rate(folder / txt_name)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            write_line(f"[FAILED] {folder}: {exc}")
            continue

        records.append(
            JitterRecord(
                folder_name=folder.name,
                folder_path=folder,
                values=values,
            )
        )

    return records, failed


def write_records(output_txt: Path, txt_names: list[str], records: list[JitterRecord]) -> None:
    output_txt.parent.mkdir(parents=True, exist_ok=True)
    with output_txt.open("w", encoding="utf-8", newline="\n") as file:
        header = ["folder_name", "folder_path", *txt_names]
        file.write("\t".join(header) + "\n")
        for record in records:
            row = [
                record.folder_name,
                str(record.folder_path),
                *[record.values[txt_name] for txt_name in txt_names],
            ]
            file.write("\t".join(row) + "\n")


def write_line(message: str) -> None:
    if tqdm is not None:
        tqdm.write(message)
    else:
        print(message)


def main() -> int:
    args = parse_args()

    input_root = args.input.expanduser().resolve()
    output_txt = args.output_txt.expanduser().resolve()

    if not input_root.is_dir():
        print(f"error: --input is not a directory: {input_root}", file=sys.stderr)
        return 2

    try:
        txt_names = validate_txt_names(args.txt)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    matches = find_complete_dirs(
        root=input_root,
        txt_names=txt_names,
        progress_enabled=not args.no_progress,
    )
    records, failed = collect_records(
        dirs=matches,
        txt_names=txt_names,
        progress_enabled=not args.no_progress,
    )
    write_records(output_txt, txt_names, records)

    print(f"txt files: {', '.join(txt_names)}")
    print(f"found complete dirs={len(matches)}, written={len(records)}, failed={failed}")
    print(f"output: {output_txt}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
