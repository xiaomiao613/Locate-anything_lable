#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


@dataclass(frozen=True)
class UntarJob:
    source_tar: Path
    output_dir: Path


@dataclass(frozen=True)
class UntarResult:
    status: str
    source_tar: Path
    output_dir: Path
    message: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recursively find .tar files named --tar_folder under --input, "
            "and extract each one to a sibling directory named after the tar file."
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
        "--tar_folder",
        required=True,
        type=str,
        help="Tar file name to extract, for example: images.tar.",
    )
    parser.add_argument(
        "--works",
        default=min(8, os.cpu_count() or 1),
        type=int,
        help="Number of parallel untar workers.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Remove an existing output directory before extracting.",
    )
    parser.add_argument(
        "--engine",
        default="auto",
        choices=("auto", "system", "python"),
        help=(
            "Untar backend. 'system' uses the OS tar command and is usually faster; "
            "'python' uses the standard library; 'auto' prefers system tar."
        ),
    )
    parser.add_argument(
        "--log-success",
        action="store_true",
        help="Print one line for every successful untar. Disabled by default for speed.",
    )
    return parser.parse_args()


def validate_tar_name(name: str) -> str:
    if not name:
        raise ValueError("--tar_folder cannot be empty")
    if Path(name).name != name or any(sep and sep in name for sep in (os.sep, os.altsep)):
        raise ValueError("--tar_folder must be one file name, not a path")
    if not name.endswith(".tar"):
        raise ValueError("--tar_folder must end with .tar")
    return name


def find_tars(root: Path, tar_name: str) -> list[Path]:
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

    for dirpath, dirnames, filenames in walk_iter:
        try:
            dirnames.sort()
            if tar_name in filenames:
                matches.append(Path(dirpath) / tar_name)
                if tqdm is not None:
                    walk_iter.set_postfix(found=len(matches))
        except OSError as exc:
            write_line(f"[scan failed] {dirpath}: {exc}")

    return sorted(matches)


def assign_jobs(matches: list[Path]) -> list[UntarJob]:
    jobs: list[UntarJob] = []
    for source_tar in matches:
        jobs.append(
            UntarJob(
                source_tar=source_tar,
                output_dir=source_tar.parent / source_tar.stem,
            )
        )
    return jobs


def resolve_engine(engine: str) -> str:
    if engine == "python":
        return "python"
    if engine == "system":
        if shutil.which("tar") is None:
            raise RuntimeError("--engine system requested, but tar command was not found")
        return "system"
    return "system" if shutil.which("tar") is not None else "python"


def untar(job: UntarJob, overwrite: bool, engine: str) -> UntarResult:
    source_tar = job.source_tar
    output_dir = job.output_dir

    try:
        if output_dir.exists():
            if not overwrite:
                return UntarResult("skipped", source_tar, output_dir, "already exists")
            shutil.rmtree(output_dir)

        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            if engine == "system":
                untar_system(source_tar, output_dir)
            else:
                untar_python(source_tar, output_dir)
            return UntarResult("ok", source_tar, output_dir)
        except Exception:
            shutil.rmtree(output_dir, ignore_errors=True)
            raise
    except Exception as exc:
        return UntarResult("failed", source_tar, output_dir, str(exc))


def untar_python(source_tar: Path, output_dir: Path) -> None:
    with tarfile.open(source_tar, mode="r") as tar:
        safe_extract(tar, output_dir)


def safe_extract(tar: tarfile.TarFile, output_dir: Path) -> None:
    target_root = output_dir.resolve()
    for member in tar.getmembers():
        target = (output_dir / member.name).resolve()
        if not is_relative_to(target, target_root):
            raise RuntimeError(f"unsafe tar member path: {member.name}")
    tar.extractall(output_dir)


def is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def untar_system(source_tar: Path, output_dir: Path) -> None:
    check_tar_safe_with_python(source_tar, output_dir)
    command = ["tar", "-xf", str(source_tar), "-C", str(output_dir)]
    proc = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(err or f"tar exited with code {proc.returncode}")


def check_tar_safe_with_python(source_tar: Path, output_dir: Path) -> None:
    with tarfile.open(source_tar, mode="r") as tar:
        target_root = output_dir.resolve()
        for member in tar.getmembers():
            target = (output_dir / member.name).resolve()
            if not is_relative_to(target, target_root):
                raise RuntimeError(f"unsafe tar member path: {member.name}")


def run_jobs(
    jobs: list[UntarJob],
    works: int,
    overwrite: bool,
    engine: str,
    log_success: bool,
) -> list[UntarResult]:
    if not jobs:
        return []

    results: list[UntarResult] = []
    ok = 0
    skipped = 0
    failed = 0
    works = max(1, works)

    progress = make_progress_bar(total=len(jobs), desc="untar files", unit="tar")

    def handle_result(result: UntarResult) -> None:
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
                handle_result(untar(job, overwrite, engine))
            return results

        with ThreadPoolExecutor(max_workers=works) as pool:
            futures = [pool.submit(untar, job, overwrite, engine) for job in jobs]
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


def print_progress(result: UntarResult, log_success: bool) -> None:
    if result.status == "ok":
        if log_success:
            write_line(f"[OK]      {result.source_tar} -> {result.output_dir}")
    elif result.status == "skipped":
        write_line(
            f"[SKIP]    {result.source_tar} -> {result.output_dir} "
            f"({result.message})"
        )
    else:
        write_line(
            f"[FAILED]  {result.source_tar} -> {result.output_dir} "
            f"({result.message})"
        )


def main() -> int:
    args = parse_args()

    try:
        tar_name = validate_tar_name(args.tar_folder)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    input_root = Path(args.input).expanduser().resolve()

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

    matches = find_tars(input_root, tar_name)
    print(f"found {len(matches)} tar files named {tar_name!r}")
    print(f"untar engine: {engine}, workers: {args.works}")

    jobs = assign_jobs(matches)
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
