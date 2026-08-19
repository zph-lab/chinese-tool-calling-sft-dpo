from __future__ import annotations

import argparse
import os
import zipfile
from pathlib import Path


INCLUDE = [
    "AGENTS.md",
    "README.md",
    "requirements.txt",
    "pyproject.toml",
    ".gitignore",
    "configs",
    "data/sample",
    "kaggle",
    "reports",
    "scripts",
    "src",
    "tests",
]

EXCLUDE_DIRS = {
    ".pytest_cache",
    "__pycache__",
    ".venv",
    "outputs",
    "data/processed",
    "dist",
}


def should_skip(path: Path, root: Path) -> bool:
    rel = path.relative_to(root).as_posix()
    parts = set(rel.split("/"))
    return bool(parts & EXCLUDE_DIRS)


def iter_files(root: Path):
    for item in INCLUDE:
        path = root / item
        if path.is_file():
            yield path
        elif path.is_dir():
            for current_root, dirs, files in os.walk(path):
                current = Path(current_root)
                dirs[:] = [name for name in dirs if not should_skip(current / name, root)]
                for file_name in files:
                    file_path = current / file_name
                    if not should_skip(file_path, root):
                        yield file_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="dist/SFT-LORA-RLHF-kaggle-posix.zip")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()

    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file_path in iter_files(root):
            arcname = file_path.relative_to(root).as_posix()
            archive.write(file_path, arcname)

    print(output)


if __name__ == "__main__":
    main()
