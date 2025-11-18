"""
CIVILIZATIONAGI Setup Configuration
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text()

setup(
    name="civilizationagi",
    version="1.0.0",
    author="KURIANGEORGE57",
    description="The Ultimate Emergent Consensus System - Multi-Agent Neural Communication",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/KURIANGEORGE57/CIVILIZATIONAGI",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.7",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.7",
    install_requires=[
        "torch>=2.0.0,<2.3.0",
        "transformers>=4.35.0,<4.45.0",
        "fastapi>=0.104.0,<0.110.0",
        "uvicorn[standard]>=0.24.0,<0.30.0",
        "matplotlib>=3.7.0,<3.10.0",
        "numpy>=1.24.0,<2.0.0",
        "seaborn>=0.12.0,<0.14.0",
        "tqdm>=4.65.0,<4.67.0",
        "requests>=2.31.0,<2.33.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.0.0",
        ],
        "notebook": [
            "jupyter>=1.0.0,<1.2.0",
            "notebook>=7.0.0,<7.3.0",
        ],
        "ngrok": [
            "pyngrok>=7.0.0,<7.2.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "civilizationagi=main:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
)
