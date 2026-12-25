"""
setup.py — Arabic Audio Understanding & Retrieval System v2
"""
from setuptools import setup, find_packages
from pathlib import Path

long_description = (Path(__file__).parent / "README.md").read_text(encoding="utf-8")

setup(
    name="arabic-audio-system",
    version="2.0.0",
    description="Deep Learning Based Arabic Audio Understanding and Retrieval System",
    long_description=long_description,
    long_description_content_type="text/markdown",
    python_requires=">=3.9",
    packages=find_packages(where="."),
    install_requires=[
        line.strip() for line in (Path(__file__).parent / "requirements.txt").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ],
    entry_points={
        "console_scripts": [
            "arabic-audio=src.pipeline:main",
            "arabic-demo=demo.app:main",
            "arabic-benchmark=evaluation.run_benchmark:main",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
    ],
)
