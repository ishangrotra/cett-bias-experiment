#!/usr/bin/env bash
set -e

PYTHON=/opt/homebrew/bin/python3.13
VENV_DIR="$(dirname "$0")/.venv"

$PYTHON -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install "transformers>=4.51.0" scikit-learn datasets matplotlib pandas tqdm

echo "Environment ready. Activate with: source .venv/bin/activate"
