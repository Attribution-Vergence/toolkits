#!/usr/bin/env python3
"""Streamingly validate image files beneath a directory with Pillow."""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Iterator

from PIL import Image, ImageFile


IMAGE_SUFFIXES = {
    ".apng",
    ".bmp",
    ".gif",
    ".ico",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}


def iter_images(root: Path) -> Iterator[Path]:
    """Yield image files without holding the directory tree in memory."""
    pending = [root]
    while pending:
        directory = pending.pop()
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            pending.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False) and Path(entry.name).suffix.lower() in IMAGE_SUFFIXES:
                            yield Path(entry.path)
                    except OSError as exc:
                        yield ScanFailure(Path(entry.path), str(exc))
        except OSError as exc:
            yield ScanFailure(directory, str(exc))


class ScanFailure(Path):
    """Sentinel for a file or directory that could not be inspected."""

    def __new__(cls, path: Path, error: str) -> "ScanFailure":
        obj = super().__new__(cls, path)
        obj.error = error
        return obj


def check_image(path_string: str) -> tuple[str, str | None]:
    """Check headers and force complete decoding, including every animation frame."""
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    try:
        with Image.open(path_string) as image:
            image.verify()

        # verify() invalidates the image object, so reopen before decoding pixels.
        with Image.open(path_string) as image:
            for frame in range(getattr(image, "n_frames", 1)):
                image.seek(frame)
                image.load()
    except Exception as exc:  # Pillow raises format-specific exception subclasses.
        return path_string, f"{type(exc).__name__}: {exc}"
    return path_string, None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory to search recursively")
    parser.add_argument(
        "--report",
        type=Path,
        required=True,
        help="JSON Lines output for unreadable/corrupt files",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(16, os.cpu_count() or 1)),
        help="number of decoder processes (default: min(16, CPU count))",
    )
    parser.add_argument(
        "--max-in-flight",
        type=int,
        default=0,
        help="maximum queued decoding jobs (default: 4 × workers)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    if not root.is_dir():
        print(f"Not a directory: {root}", file=sys.stderr)
        return 2
    if args.workers < 1:
        print("--workers must be at least 1", file=sys.stderr)
        return 2

    max_in_flight = args.max_in_flight or args.workers * 4
    if max_in_flight < 1:
        print("--max-in-flight must be at least 1", file=sys.stderr)
        return 2

    args.report.parent.mkdir(parents=True, exist_ok=True)
    checked = corrupt = scan_failures = 0
    iterator = iter_images(root)

    with args.report.open("w", encoding="utf-8") as report, ProcessPoolExecutor(args.workers) as executor:
        pending = set()
        exhausted = False
        while pending or not exhausted:
            while not exhausted and len(pending) < max_in_flight:
                try:
                    item = next(iterator)
                except StopIteration:
                    exhausted = True
                    break
                if isinstance(item, ScanFailure):
                    scan_failures += 1
                    report.write(json.dumps({"path": str(item), "error": item.error}, ensure_ascii=False) + "\n")
                    continue
                pending.add(executor.submit(check_image, str(item)))

            if not pending:
                continue
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                checked += 1
                path, error = future.result()
                if error is not None:
                    corrupt += 1
                    report.write(json.dumps({"path": path, "error": error}, ensure_ascii=False) + "\n")
                if checked % 10_000 == 0:
                    print(f"checked={checked:,} corrupt={corrupt:,} scan_failures={scan_failures:,}", flush=True)

    print(
        f"complete: checked={checked:,} corrupt={corrupt:,} scan_failures={scan_failures:,} report={args.report}",
        flush=True,
    )
    return 1 if corrupt or scan_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
