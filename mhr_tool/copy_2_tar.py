#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


@dataclass(frozen=True)
class TarJob:
    source_dir: Path
    output_tar: Path


@dataclass(frozen=True)
class TarResult:
    status: str
    source_dir: Path
    output_tar: Path
    message: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recursively find directories named --name under --input, "
            "archive each one as .tar, and save it under --output/<parent>/."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        required=True,
        type=str,
        help="Root directory to scan.",
    )
    parser.add_argument(
        "--name",
        required=False,
        default="images",
        type=str,
        help="Directory name to find, for example: images.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=str,
        help="Output root directory.",
    )
    parser.add_argument(
        "--works",
        default=min(8, os.cpu_count() or 1),
        type=int,
        help="Number of parallel tar workers.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing tar files.",
    )
    parser.add_argument(
        "--engine",
        default="auto",
        choices=("auto", "system", "python"),
        help=(
            "Tar backend. 'system' uses the OS tar command and is usually faster; "
            "'python' uses the standard library; 'auto' prefers system tar."
        ),
    )
    parser.add_argument(
        "--log-success",
        action="store_true",
        help="Print one line for every successful tar. Disabled by default for speed.",
    )
    return parser.parse_args()


def validate_name(name: str) -> str:
    if not name:
        raise ValueError("--name cannot be empty")
    if Path(name).name != name or any(sep and sep in name for sep in (os.sep, os.altsep)):
        raise ValueError("--name must be one directory name, not a path")
    return name


def find_dirs(root: Path, name: str) -> list[Path]:
    matches: list[Path] = []
    walk_iter = os.walk(root)
    if tqdm is not None:
        walk_iter = tqdm(
            walk_iter,
            desc="scan dirs",
            unit="dir",
            ascii=True,
            dynamic_ncols=True,
        )

    for dirpath, dirnames, _ in walk_iter:
        try:
            base = Path(dirpath)
            if base.name == name:
                matches.append(base)
                dirnames[:] = []
                if tqdm is not None:
                    walk_iter.set_postfix(found=len(matches))
                continue

            # Keep traversal deterministic. This also makes console output stable.
            dirnames.sort()
        except OSError as exc:
            write_line(f"[scan failed] {dirpath}: {exc}")

    return sorted(matches)


def parent_label(path: Path) -> str:
    parent_name = path.parent.name
    if parent_name:
        return parent_name
    drive = path.parent.drive.rstrip(":")
    return drive or "root"


def assign_jobs(matches: list[Path], output_root: Path) -> list[TarJob]:
    jobs: list[TarJob] = []
    used: set[Path] = set()

    for source_dir in matches:
        output_dir = output_root / parent_label(source_dir)
        base_tar = output_dir / f"{source_dir.name}.tar"
        output_tar = base_tar

        index = 2
        while output_tar in used:
            output_tar = output_dir / f"{source_dir.name}_{index}.tar"
            index += 1

        used.add(output_tar)
        jobs.append(TarJob(source_dir=source_dir, output_tar=output_tar))

    return jobs


def resolve_engine(engine: str) -> str:
    if engine == "python":
        return "python"
    if engine == "system":
        if shutil.which("tar") is None:
            raise RuntimeError("--engine system requested, but tar command was not found")
        return "system"
    return "system" if shutil.which("tar") is not None else "python"


def make_tar(job: TarJob, overwrite: bool, engine: str) -> TarResult:
    source_dir = job.source_dir
    output_tar = job.output_tar

    try:
        output_tar.parent.mkdir(parents=True, exist_ok=True)

        if output_tar.exists() and not overwrite:
            return TarResult("skipped", source_dir, output_tar, "already exists")

        temp_tar = output_tar.with_name(
            f".{output_tar.name}.tmp.{os.getpid()}.{threading.get_ident()}"
        )
        if temp_tar.exists():
            temp_tar.unlink()

        try:
            if engine == "system":
                make_tar_system(source_dir, temp_tar)
            else:
                make_tar_python(source_dir, temp_tar)

            if output_tar.exists() and not overwrite:
                temp_tar.unlink(missing_ok=True)
                return TarResult("skipped", source_dir, output_tar, "already exists")

            os.replace(temp_tar, output_tar)
            return TarResult("ok", source_dir, output_tar)
        except Exception:
            temp_tar.unlink(missing_ok=True)
            raise
    except Exception as exc:
        return TarResult("failed", source_dir, output_tar, str(exc))


def make_tar_python(source_dir: Path, output_tar: Path) -> None:
    with tarfile.open(output_tar, mode="w", format=tarfile.PAX_FORMAT) as tar:
        tar.add(source_dir, arcname=source_dir.name, recursive=True)


def make_tar_system(source_dir: Path, output_tar: Path) -> None:
    command = [
        "tar",
        "-cf",
        str(output_tar),
        "-C",
        str(source_dir.parent),
        source_dir.name,
    ]
    proc = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(err or f"tar exited with code {proc.returncode}")


def run_jobs(
    jobs: list[TarJob],
    works: int,
    overwrite: bool,
    engine: str,
    log_success: bool,
) -> list[TarResult]:
    if not jobs:
        return []

    results: list[TarResult] = []
    ok = 0
    skipped = 0
    failed = 0
    works = max(1, works)

    progress = make_progress_bar(total=len(jobs), desc="tar dirs", unit="dir")

    def handle_result(result: TarResult) -> None:
        nonlocal ok, skipped, failed
        results.append(result)
        if result.status == "ok":
            ok += 1
        elif result.status == "skipped":
            skipped += 1
        else:
            failed += 1
        print_progress(result, log_success=log_success)
        update_progress_bar(progress, ok=ok, skipped=skipped, failed=failed)

    try:
        if works == 1:
            for job in jobs:
                handle_result(make_tar(job, overwrite, engine))
            return results

        with ThreadPoolExecutor(max_workers=works) as pool:
            futures = [pool.submit(make_tar, job, overwrite, engine) for job in jobs]
            for future in as_completed(futures):
                handle_result(future.result())
    finally:
        close_progress_bar(progress)

    return results


def make_progress_bar(total: int, desc: str, unit: str):
    if tqdm is None:
        return None
    return tqdm(total=total, desc=desc, unit=unit, ascii=True, dynamic_ncols=True)


def update_progress_bar(progress, ok: int, skipped: int, failed: int) -> None:
    if progress is None:
        return
    progress.update(1)
    progress.set_postfix(ok=ok, skipped=skipped, failed=failed)


def close_progress_bar(progress) -> None:
    if progress is not None:
        progress.close()


def write_line(message: str) -> None:
    if tqdm is not None:
        tqdm.write(message)
    else:
        print(message)


def print_progress(result: TarResult, log_success: bool) -> None:
    if result.status == "ok":
        if log_success:
            write_line(f"[OK]      {result.source_dir} -> {result.output_tar}")
    elif result.status == "skipped":
        write_line(
            f"[SKIP]    {result.source_dir} -> {result.output_tar} "
            f"({result.message})"
        )
    else:
        write_line(
            f"[FAILED]  {result.source_dir} -> {result.output_tar} "
            f"({result.message})"
        )


def main() -> int:
    args = parse_args()

    try:
        target_name = validate_name(args.name)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    input_root = Path(args.input).expanduser().resolve()
    output_root = Path(args.output).expanduser().resolve()

    if not input_root.is_dir():
        print(f"error: --input is not a directory: {input_root}", file=sys.stderr)
        return 2
    if args.works <= 0:
        print("error: --works must be greater than 0", file=sys.stderr)
        return 2
    try:
        engine = resolve_engine(args.engine)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    matches = find_dirs(input_root, target_name)
    print(f"found {len(matches)} directories named {target_name!r}")
    print(f"tar engine: {engine}, workers: {args.works}")

    jobs = assign_jobs(matches, output_root)
    results = run_jobs(
        jobs=jobs,
        works=args.works,
        overwrite=args.overwrite,
        engine=engine,
        log_success=args.log_success,
    )

    ok = sum(1 for item in results if item.status == "ok")
    skipped = sum(1 for item in results if item.status == "skipped")
    failed = sum(1 for item in results if item.status == "failed")
    print(f"done: ok={ok}, skipped={skipped}, failed={failed}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
