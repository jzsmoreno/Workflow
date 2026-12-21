"""Setup script for the workflow package."""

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


with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

about = {}
ROOT_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = ROOT_DIR / "workflow"
with open(PACKAGE_DIR / "VERSION") as f:
    _version = f.read().strip()
    about["__version__"] = _version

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
    install_requires=_read_requirements("requirements.txt"),
    extras_require={"dev": _read_requirements("requirements-dev.txt")},
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    # tensorflow==2.15.0 supports Python 3.9-3.11
    python_requires=">=3.10,<3.12",
)
