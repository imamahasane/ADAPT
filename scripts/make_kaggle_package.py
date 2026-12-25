
from __future__ import annotations

import argparse
import json
import re
import shutil
import zipfile
from pathlib import Path

import _bootstrap  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
CODE = ("adapt", "configs", "docs", "notebooks", "scripts", "tests")
CODE_FILES = ("README.md", "LICENSE", "CITATION.cff", "requirements.txt", "pyproject.toml")
SECRET = re.compile(r"KGAT_\w{16,}|hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|\"key\"\s*:\s*\"[0-9a-f]{32}\"")


def code_files() -> list[Path]:
    files = [ROOT / f for f in CODE_FILES]
    for folder in CODE:
        files += [p for p in (ROOT / folder).rglob("*") if p.is_file()]
    return sorted(
        p for p in files if not any(part.startswith((".", "__pycache__")) for part in p.relative_to(ROOT).parts)
    )


def write_metadata(path: Path, content: dict) -> None:
    path.write_text(json.dumps(content, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="folder with train/val/test.jsonl, global/ and local/")
    parser.add_argument("--weights", type=Path, default=ROOT / "data/weights/swinv2_tiny/model.safetensors")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--user", required=True, help="your Kaggle user name (not a password or token)")
    args = parser.parse_args()
    folders = {name: args.output / name for name in ("code", "data", "notebook")}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)

    code = folders["code"] / "adapt-code.zip"
    with zipfile.ZipFile(code, "w", zipfile.ZIP_DEFLATED) as z:
        for path in code_files():
            if path.suffix in {".py", ".md", ".yaml", ".toml", ".json", ".txt", ".ipynb"} and SECRET.search(
                path.read_text()
            ):
                raise SystemExit(f"{path} looks like it contains an access token. Remove it first.")
            z.write(path, Path("ADAPT") / path.relative_to(ROOT))

    slug = args.data.name.replace("_", "-")
    data = folders["data"] / f"{slug}.zip"
    with zipfile.ZipFile(data, "w", zipfile.ZIP_STORED) as z:  # images are already compressed
        for name in ("train.jsonl", "val.jsonl", "test.jsonl"):
            z.write(args.data / name, f"{args.data.name}/{name}")
        for name in ("data_report.json", "selection.json"):
            if (args.data / name).exists():
                z.write(args.data / name, f"{args.data.name}/{name}")
        for folder in ("global", "local"):
            for path in sorted((args.data / folder).rglob("*")):
                if path.is_file() and not path.name.startswith("partial_"):
                    z.write(path, f"{args.data.name}/{path.relative_to(args.data)}")
        z.write(args.weights, "weights/swinv2_tiny/model.safetensors")

    names = {"code": "adapt-code", "data": f"adapt-{slug}"}
    for key, name in names.items():  # `kaggle datasets create` is private unless --public is given
        write_metadata(
            folders[key] / "dataset-metadata.json",
            {"title": name, "id": f"{args.user}/{name}", "licenses": [{"name": "other"}]},
        )
    shutil.copy2(ROOT / "notebooks/ADAPT_Kaggle_Training.ipynb", folders["notebook"])
    write_metadata(
        folders["notebook"] / "kernel-metadata.json",
        {
            "id": f"{args.user}/adapt-pilot",
            "title": "adapt-pilot",
            "code_file": "ADAPT_Kaggle_Training.ipynb",
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": True,
            "dataset_sources": [f"{args.user}/{n}" for n in names.values()],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        },
    )
    for path in (code, data):
        print(f"{path}: {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
