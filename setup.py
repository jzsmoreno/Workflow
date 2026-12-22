"""Setup script for the workflow package."""

import re
import subprocess
import sys
from pathlib import Path

import setuptools


def _read_requirements(path: str) -> list:
    """Read non-comment, non-option lines from a requirements file."""
    requirements = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and not line.startswith("-"):
                requirements.append(line)
    return requirements


def _detect_cuda_version():
    """Detect the CUDA version available on the machine running setup.py.

    Checks ``nvidia-smi`` (driver-reported CUDA), then ``nvcc`` (toolkit),
    then an already-imported ``torch``. Returns e.g. ``"13.5"``, or ``None``
    when no CUDA stack is present.
    """
    for command, pattern in (
        (["nvidia-smi"], r"CUDA Version:\s*(\d+(?:\.\d+)?)"),
        (["nvcc", "--version"], r"release\s+(\d+(?:\.\d+)?)"),
    ):
        try:
            output = subprocess.run(command, capture_output=True, text=True, timeout=10).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        match = re.search(pattern, output)
        if match:
            return match.group(1)
    try:
        import torch

        return torch.version.cuda
    except Exception:
        return None


#: PyTorch wheel channels, newest first: (channel suffix, CUDA version it
#: targets). Wheels bundle the CUDA runtime, so a cuX.Y wheel runs on any
#: driver supporting CUDA >= X.Y; the newest channel <= the detected CUDA
#: version is selected. Older channels (cu118/cu121/cu124) no longer publish
#: wheels, so users with older CUDA fall back to the default PyPI torch.
_CUDA_CHANNELS = (
    ("cu135", 13.5),
    ("cu130", 13.0),
    ("cu128", 12.8),
    ("cu126", 12.6),
)

#: Latest torch release published on each channel index. ``+cuXXX`` wheels
#: live at https://download.pytorch.org/whl/<channel>, not on PyPI, so GPU
#: installs need the matching index (see the hint printed at install time).
_CUDA_TORCH = {
    "cu135": "2.16.0+cu135",
    "cu130": "2.14.1+cu130",
    "cu128": "2.11.0+cu128",
    "cu126": "2.14.1+cu126",
}


def _torch_requirements():
    """torch entry matched to the machine's CUDA, plus an install hint."""
    cuda_version = _detect_cuda_version()
    if cuda_version is None:
        return ["torch"], None
    for channel, cuda in _CUDA_CHANNELS:
        if cuda <= float(cuda_version):
            spec = f"torch=={_CUDA_TORCH[channel]}"
            hint = (
                f"CUDA {cuda_version} detected -> {spec}. '+cuXXX' wheels are not "
                f"on PyPI; if pip cannot find them, install with:\n"
                f"    pip install --extra-index-url "
                f"https://download.pytorch.org/whl/{channel} ."
            )
            return [spec], channel
    return ["torch"], None


with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

about = {}
ROOT_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = ROOT_DIR / "workflow"
with open(PACKAGE_DIR / "VERSION") as f:
    _version = f.read().strip()
    about["__version__"] = _version

# torch/torchaudio/torchvision are resolved at install time against the
# machine's CUDA version: only torch is imported by the package code, and
# the plain PyPI entries are replaced by the matching +cuXXX GPU wheel (or
# left as plain torch when no CUDA stack is detected).
_requirements = [
    r
    for r in _read_requirements("requirements.txt")
    if r not in ("torch", "torchaudio", "torchvision")
]
_torch_reqs, _cuda_channel = _torch_requirements()
_requirements.extend(_torch_reqs)
if _cuda_channel:
    print(
        f"NOTE: {_CUDA_TORCH[_cuda_channel]} will be required; '+cuXXX' wheels "
        f"are served by https://download.pytorch.org/whl/{_cuda_channel}, "
        f"which pip does not search by default.",
        file=sys.stderr,
    )

setuptools.setup(
    name="workflow",
    version=about["__version__"],
    author="J. A. Moreno-Guerra",
    author_email="jzs.gm27@gmail.com",
    description=(
        "Collection of machine learning projects from lab to production: "
        "partial joins on dataframes, time series forecasting with neural "
        "networks, fraud detection with self-organizing maps, GRASP "
        "territory optimization, machine translation, and Streamlit apps."
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/jzsmoreno/Workflow",
    project_urls={"Bug Tracker": "https://github.com/jzsmoreno/Workflow/issues"},
    license="MIT",
    packages=[
        "workflow",
        "workflow.covariate_forecasting",
        "workflow.dataframe_partial_join",
        "workflow.forecasting",
        "workflow.fraud_detection",
        "workflow.heuristic",
        "workflow.translator",
    ],
    install_requires=_requirements,
    extras_require={"dev": _read_requirements("requirements-dev.txt")},
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    # tensorflow>=2.15.0 supports
    python_requires=">=3.10",
)
