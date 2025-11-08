"""Setup script for embedding-rag package."""

from setuptools import setup, find_packages

setup(
    name="embedding-rag",
    version="0.1.0",
    description="Hebrew Embedding Model Training and RAG System",
    author="Your Name",
    author_email="your.email@example.com",
    packages=find_packages(where="."),
    package_dir={"": "."},
    python_requires=">=3.10",
    install_requires=[
        "transformers>=4.44",
        "sentence-transformers>=3.0",
        "datasets>=2.19",
        "faiss-cpu>=1.8.0",
        "hydra-core>=1.3",
        "omegaconf>=2.3",
        "python-dotenv",
        "ujson",
        "numpy",
        "scikit-learn",
        "beautifulsoup4",
        "lxml",
    ],
    extras_require={
        "train": [
            "rank-bm25",
            "mlflow",
            "tensorboard",
        ],
        "serve": [
            "fastapi",
            "uvicorn[standard]",
            "hnswlib",
        ],
        "dev": [
            "pytest",
            "pytest-cov",
            "black",
            "isort",
            "mypy",
        ],
    },
)

