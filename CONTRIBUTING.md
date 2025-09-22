# Contributing Guide

Thanks for your interest in improving Dirichlet Forest!

1. **Setup**: create a virtual environment and install the project in editable mode with the development extras:
   ```bash
   python -m pip install --upgrade pip
   pip install -e .[dev,test]
   ```
2. **Style**: format code with [Black](https://github.com/psf/black) and [isort](https://github.com/PyCQA/isort); lint with [Ruff](https://github.com/astral-sh/ruff).
   ```bash
   black .
   isort .
   ruff check .
   ```
3. **Tests**: run the pytest suite before sending pull requests:
   ```bash
   pytest
   ```
4. **Pull Requests**: reference the issue being fixed, describe the motivation and testing performed, and ensure CI passes.

For substantial changes (new datasets, experiment protocols, API modifications) please open an issue first so we can align on design and scope.
