"""
Setup script for AmbedkarGPT SEMRAG system."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="ambedkargpt",
    version="1.0.0",
    author="Kalpit Pvt Ltd Candidate",
    author_email="candidate@example.com",
    description="SEMRAG-based Q&A system for Dr. B.R. Ambedkar's works",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/candidate/ambedkargpt",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Text Processing :: Linguistic",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.9",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "black>=22.0.0",
            "flake8>=5.0.0",
            "mypy>=1.0.0",
        ],
        "gpu": [
            "torch>=2.0.0",
            "transformers>=4.30.0",
            "accelerate>=0.20.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "ambedkargpt=src.pipeline.ambedkargpt:main",
            "ambedkargpt-demo=demo:main",
        ],
    },
    include_package_data=True,
    package_data={
        "ambedkargpt": [
            "config.yaml",
            "data/*",
        ],
    },
    keywords=[
        "rag",
        "semrag", 
        "knowledge-graph",
        "question-answering",
        "dr-ambedkar",
        "semantic-search",
        "entity-extraction",
        "community-detection",
        "llm",
        "nlp"
    ],
    project_urls={
        "Bug Reports": "https://github.com/candidate/ambedkargpt/issues",
        "Source": "https://github.com/candidate/ambedkargpt",
        "Documentation": "https://github.com/candidate/ambedkargpt/blob/main/README.md",
    },
)
