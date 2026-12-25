
from __future__ import annotations

import argparse
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

import _bootstrap  # noqa: F401
import torch

VERSION = "2.3.2.post1"
REPOSITORY = "https://github.com/state-spaces/mamba"


def wheel_name(torch_version: str, cuda: str, new_abi: bool, python: tuple[int, int]) -> str:
    """Name of the prebuilt release file, following get_wheel_url in the official setup.py."""
    major, minor = torch_version.split("+")[0].split(".")[:2]
    tag = f"cp{python[0]}{python[1]}"
    build = f"cu{cuda.split('.')[0]}torch{major}.{minor}cxx11abi{str(new_abi).upper()}"
    return f"mamba_ssm-{VERSION}+{build}-{tag}-{tag}-linux_x86_64.whl"


def pip(*args: str) -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args], check=True)


def check_gpu() -> None:
    if platform.system() != "Linux" or not torch.cuda.is_available():
        raise SystemExit(
            "The official mamba-ssm needs Linux and an NVIDIA GPU. On Kaggle select the accelerator 'GPU T4 x2'."
        )
    p = torch.cuda.get_device_properties(0)
    if (p.major, p.minor) < (7, 5):
        raise SystemExit(
            f"{p.name} has compute capability {p.major}.{p.minor}. "
            "Official mamba-ssm kernels are built for 7.5 and newer. "
            "On Kaggle select 'GPU T4 x2' instead of 'GPU P100'."
        )


def build_folder() -> str:
    """Compiled wheels only work with the PyTorch, CUDA and Python they were built for, so each has its own folder."""
    return (
        f"torch{torch.__version__.split('+')[0]}-cuda{torch.version.cuda}-py{sys.version_info[0]}.{sys.version_info[1]}"
    )


def saved_wheel(folders: list[Path]) -> Path | None:
    for folder in folders:
        for wheel in sorted((folder / build_folder()).glob(f"mamba_ssm-{VERSION}*.whl")):
            return wheel
    return None


def install(save: Path | None = None, search: list[Path] | None = None) -> None:
    missing = [
        m
        for m in ("einops", "triton", "transformers", "huggingface_hub", "packaging")
        if importlib.util.find_spec(m) is None
    ]
    if missing:
        pip(*missing)
    if saved := saved_wheel(search or []):
        print("Using the wheel compiled in an earlier session:", saved)
        pip("--no-deps", str(saved))
        return
    name = wheel_name(torch.__version__, torch.version.cuda, torch._C._GLIBCXX_USE_CXX11_ABI, sys.version_info[:2])
    with tempfile.TemporaryDirectory() as folder:
        # pip rejects the build details in the release file name; the official setup.py renames it the same way.
        public, _, tags = name.partition("+")
        target = Path(folder) / f"{public}-{tags.partition('-')[2]}"
        try:
            print("Downloading", name)
            urllib.request.urlretrieve(f"{REPOSITORY}/releases/download/v{VERSION}/{name}", target)
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            print(f"No prebuilt wheel for torch {torch.__version__}; compiling from source (up to an hour).")
            pip("ninja", "wheel", "setuptools")
            os.environ["MAMBA_FORCE_BUILD"] = "TRUE"
            source = f"git+{REPOSITORY}.git@v{VERSION}"
            command = [sys.executable, "-m", "pip", "wheel", "--no-build-isolation", "--no-deps", "-w", folder, source]
            subprocess.run(command, check=True)
            built = next(Path(folder).glob("mamba_ssm-*.whl"))
            pip("--no-deps", str(built))
            if save:
                (save / build_folder()).mkdir(parents=True, exist_ok=True)
                print("Kept for later sessions:", shutil.copy2(built, save / build_folder()))
        else:
            pip("--no-deps", str(target))


def verify() -> None:
    """Run the official layer on the GPU and compare output and gradients with the written-out equations."""
    from mamba_ssm import Mamba

    from adapt.models.mamba_reference import ReferenceMamba

    torch.manual_seed(0)
    options = {"d_model": 256, "d_state": 16, "d_conv": 4, "expand": 2}
    official, reference = Mamba(**options).cuda(), ReferenceMamba(**options).cuda()
    reference.load_state_dict(official.state_dict())
    x = torch.randn(2, 16, 256, device="cuda")
    outputs, gradients = [], []
    for layer in (official, reference):
        y = layer(x)
        y.square().mean().backward()
        outputs.append(y.detach())
        gradients.append(layer.in_proj.weight.grad)
    for what, (a, b) in (("output", outputs), ("gradient", gradients)):
        error = ((a - b).norm() / b.norm()).item()
        print(f"Relative {what} difference, official against reference: {error:.2e}")
        if error > 1e-3:
            raise SystemExit("The official Mamba kernel does not match the reference equations.")
    print("Official mamba-ssm works on", torch.cuda.get_device_name())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--save", type=Path, help="folder that receives the wheel if it has to be compiled")
    parser.add_argument(
        "--search", type=Path, nargs="*", default=[], help="folders filled by --save in earlier sessions"
    )
    args = parser.parse_args()
    check_gpu()
    if not args.verify and importlib.util.find_spec("mamba_ssm") is None:
        install(args.save, args.search)
        importlib.invalidate_caches()
    verify()


if __name__ == "__main__":
    main()
