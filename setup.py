import re
from pathlib import Path

from setuptools import setup


def get_version():
    with open(Path(__file__).parent / "ct_patientflow" / "__init__.py") as f:
        for line in f:
            if line.startswith("__version__"):
                return re.split(r"['\"]", line)[1]


setup(
    name="ct_patientflow",
    version=get_version(),
    description="A package containing Flow Matching models to generate mixed-type longitudinal clinical data.",
    author="Ruben Branco, Piero Fariselli, Sara Madeira",
    author_email="rmbranco@fc.ul.pt",
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3",
    ],
    keywords="mixed-type longitudinal clinical data, generative models, deep learning",
    packages=[
        "ct_patientflow",
        "ct_patientflow.models",
    ],
    python_requires=">=3.11",
    # Exact versions of the environment that produced the paper's results (Python 3.11.11,
    # CUDA 12): other versions may change the results in the last digits.
    install_requires=[
        "torch==2.5.1",
        "lightning==2.5.0.post0",
        "numpy==2.2.3",
        "pandas==2.2.3",
        "scikit-learn==1.5.2",
        "scipy==1.15.1",
        "xformers==0.0.28.post3",
        "torchdiffeq==0.2.5",
        "numba==0.61.2",
        # Not on PyPI: the commit that was installed (same code as its later commits).
        "msas-pytorch @ git+https://github.com/RubenBranco/msas-pytorch@0d7a54b32d6cb2849d893b2ac06955644b32ada1",
    ],
    extras_require={
        # Training, generation, evaluation and figures (the scripts of the paper).
        "experiments": [
            "torchcfm==1.0.5",
            "wandb==0.19.7",
            "matplotlib==3.10.0",
            "seaborn==0.13.2",
            "joblib==1.4.2",
            "tqdm==4.67.1",
            "pyarrow==19.0.0",
        ],
        # The TimeDiff baseline (ct_patientflow/timediff.py); the clone comes from
        # third_party/fetch_timediff.sh.
        "timediff": [
            "ema-pytorch==0.2.3",
            "accelerate==1.4.0",
            "einops==0.8.1",
            "torchcde==0.2.5",
            "matplotlib==3.10.0",
            "seaborn==0.13.2",
            "tqdm==4.67.1",
        ],
        "dev": ["pytest==9.2.0", "torchmetrics==1.6.1"],
    },
    url="https://github.com/RubenBranco/CT-PatientFlow",
)
