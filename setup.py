from setuptools import setup, find_packages

setup(
    name="onegpu",
    version="0.1.0",
    description="A low-level GPU engine. Single-GPU allocator, tensor, and ops.",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    packages=find_packages(include=["onegpu*"]),
    install_requires=[
        "torch>=2.0.0",
    ],
    extras_require={
        "dev": ["pytest>=7.0"],
    },
    python_requires=">=3.8",
    license="MIT",
)
