#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


@dataclass(frozen=True)
class CopyJob:
    source_dir: Path
    output_dir: Path


@dataclass(frozen=True)
class CopyResult:
    status: str
    source_dir: Path
    output_dir: Path
    message: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read folder names from --txt, recursively find matching directories "
            "under --input, and copy them to --output."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--txt",
        required=True,
        type=Path,
        help="Text file containing folder names, one name per line.",
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Root directory to scan recursively.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output root directory.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing copied folders.",
    )
    parser.add_argument(
        "--works",
        default=min(8, os.cpu_count() or 1),
        type=int,
        help="Number of parallel copy workers.",
    )
    parser.add_argument(
        "--engine",
        default="auto",
        choices=("auto", "system", "python"),
        help=(
            "Copy backend. 'system' uses cp -a and is usually faster; "
            "'python' uses shutil.copytree; 'auto' prefers system cp."
        ),
    )
    parser.add_argument(
        "--log-success",
        action="store_true",
        help="Print one line for every copied folder.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable progress bar.",
    )
    return parser.parse_args()


def read_folder_names(txt_path: Path) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()

    with txt_path.open("r", encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            name = line.strip()
            if not name or name.startswith("#"):
                continue
            if Path(name).name != name or any(sep and sep in name for sep in (os.sep, os.altsep)):
                raise ValueError(f"line {line_no}: folder name must not be a path: {name!r}")
            if name not in seen:
                seen.add(name)
                names.append(name)

    if not names:
        raise ValueError("--txt does not contain any folder names")
    return names


def find_dirs(root: Path, names: set[str], output_root: Path | None, progress_enabled: bool) -> list[Path]:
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

    for dirpath, dirnames, _ in walk_iter:
        try:
            base = Path(dirpath)
            if output_root is not None and is_relative_to(base.resolve(), output_root):
                dirnames[:] = []
                continue

            if base.name in names:
                matches.append(base)
                dirnames[:] = []
                if progress_enabled and tqdm is not None:
                    walk_iter.set_postfix(found=len(matches))
                continue

            dirnames.sort()
        except OSError as exc:
            write_line(f"[scan failed] {dirpath}: {exc}")

    return sorted(matches)


def is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def assign_jobs(matches: list[Path], output_root: Path) -> list[CopyJob]:
    jobs: list[CopyJob] = []
    used: set[Path] = set()

    for source_dir in matches:
        output_dir = output_root / source_dir.name
        index = 2
        while output_dir in used:
            output_dir = output_root / f"{source_dir.name}_{index}"
            index += 1

        used.add(output_dir)
        jobs.append(CopyJob(source_dir=source_dir, output_dir=output_dir))

    return jobs


def resolve_engine(engine: str) -> str:
    if engine == "python":
        return "python"
    if engine == "system":
        if shutil.which("cp") is None:
            raise RuntimeError("--engine system requested, but cp command was not found")
        return "system"
    return "system" if shutil.which("cp") is not None else "python"


def copy_folder(job: CopyJob, overwrite: bool, engine: str) -> CopyResult:
    source_dir = job.source_dir
    output_dir = job.output_dir

    try:
        if output_dir.exists():
            if not overwrite:
                return CopyResult("skipped", source_dir, output_dir, "already exists")
            shutil.rmtree(output_dir)

        output_dir.parent.mkdir(parents=True, exist_ok=True)

        temp_dir = output_dir.with_name(
            f".{output_dir.name}.tmp.{os.getpid()}.{threading.get_ident()}"
        )
        if temp_dir.exists():
            shutil.rmtree(temp_dir)

        try:
            if engine == "system":
                copy_folder_system(source_dir, temp_dir)
            else:
                copy_folder_python(source_dir, temp_dir)

            if output_dir.exists() and not overwrite:
                shutil.rmtree(temp_dir, ignore_errors=True)
                return CopyResult("skipped", source_dir, output_dir, "already exists")
            if output_dir.exists():
                shutil.rmtree(output_dir)

            os.replace(temp_dir, output_dir)
        except Exception:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise

        return CopyResult("ok", source_dir, output_dir)
    except Exception as exc:  # noqa: BLE001
        return CopyResult("failed", source_dir, output_dir, str(exc))


def copy_folder_python(source_dir: Path, output_dir: Path) -> None:
    shutil.copytree(source_dir, output_dir)


def copy_folder_system(source_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=False)
    command = ["cp", "-a", f"{source_dir}/.", str(output_dir)]
    proc = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(err or f"cp exited with code {proc.returncode}")


def run_jobs(
    jobs: list[CopyJob],
    works: int,
    overwrite: bool,
    engine: str,
    log_success: bool,
    progress_enabled: bool,
) -> list[CopyResult]:
    if not jobs:
        return []

    results: list[CopyResult] = []
    ok = 0
    skipped = 0
    failed = 0
    works = max(1, works)

    progress = make_progress_bar(
        total=len(jobs),
        desc="copy folders",
        unit="folder",
        enabled=progress_enabled,
    )

    def handle_result(result: CopyResult) -> None:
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
                handle_result(copy_folder(job, overwrite, engine))
            return results

        with ThreadPoolExecutor(max_workers=works) as pool:
            futures = [pool.submit(copy_folder, job, overwrite, engine) for job in jobs]
            for future in as_completed(futures):
                handle_result(future.result())
    finally:
        close_progress_bar(progress)

    return results


def make_progress_bar(total: int, desc: str, unit: str, enabled: bool):
    if not enabled or tqdm is None:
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


def print_progress(result: CopyResult, log_success: bool) -> None:
    if result.status == "ok":
        if log_success:
            write_line(f"[OK]      {result.source_dir} -> {result.output_dir}")
    elif result.status == "skipped":
        write_line(f"[SKIP]    {result.source_dir} -> {result.output_dir} ({result.message})")
    else:
        write_line(f"[FAILED]  {result.source_dir} -> {result.output_dir} ({result.message})")


def main() -> int:
    args = parse_args()

    txt_path = args.txt.expanduser().resolve()
    input_root = args.input.expanduser().resolve()
    output_root = args.output.expanduser().resolve()

    if not txt_path.is_file():
        print(f"error: --txt is not a file: {txt_path}", file=sys.stderr)
        return 2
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

    try:
        folder_names = read_folder_names(txt_path)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    output_exclude = output_root if is_relative_to(output_root, input_root) else None
    matches = find_dirs(
        root=input_root,
        names=set(folder_names),
        output_root=output_exclude,
        progress_enabled=not args.no_progress,
    )
    jobs = assign_jobs(matches, output_root)
    found_names = {path.name for path in matches}
    missing_names = [name for name in folder_names if name not in found_names]

    print(f"loaded {len(folder_names)} folder names from {txt_path}")
    print(f"found {len(matches)} matching folders under {input_root}")
    print(f"copy engine: {engine}, workers: {args.works}")
    if missing_names:
        print(f"missing {len(missing_names)} folder names: {', '.join(missing_names)}")

    results = run_jobs(
        jobs=jobs,
        works=args.works,
        overwrite=args.overwrite,
        engine=engine,
        log_success=args.log_success,
        progress_enabled=not args.no_progress,
    )

    ok = sum(1 for item in results if item.status == "ok")
    skipped = sum(1 for item in results if item.status == "skipped")
    failed = sum(1 for item in results if item.status == "failed")
    print(f"done: ok={ok}, skipped={skipped}, failed={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
