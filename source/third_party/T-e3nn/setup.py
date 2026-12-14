from setuptools import find_packages, setup

setup(
    name="e3nn",
    version="0.5.0+spin",
    description="Equivariant convolutional neural networks for the group E(3) with time-reversal spin parity support (T-e3nn).",
    url="https://github.com/Hongyu-yu/T-e3nn",
    license="MIT",
    python_requires=">=3.9",
    packages=find_packages(include=["e3nn", "e3nn.*"]),
    install_requires=[
        "sympy",
        "scipy",
        "torch>=1.8.0",
        "opt_einsum_fx>=0.1.4",
    ],
)
