"""Setup configuration for Narrative-Driven Auto-Editor."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [
        line.strip()
        for line in fh
        if line.strip() and not line.startswith("#")
    ]

setup(
    name="narrative-auto-editor",
    version="1.0.0",
    author="Shubham Kumar",
    description="AI-powered narrative-driven video editor for wedding footage",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Shubham-kumar2311/Narrative-Driven-Auto-Editor",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "auto-editor=src.main:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Multimedia :: Video",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
