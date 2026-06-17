from setuptools import setup, find_packages

with open("README.md", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="lpann",
    version="1.0.0",
    description="Solver-integrated alternating neural network framework for "
                "inverse linear, integer, and mixed-integer optimization",
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24", "scipy>=1.10", "pandas>=2.0",
        "jax>=0.4.20", "jaxlib>=0.4.20", "flax>=0.7.5", "optax>=0.1.7",
        "highspy>=1.7.0", "matplotlib>=3.7",
    ],
    license="MIT",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Mathematics",
    ],
)
