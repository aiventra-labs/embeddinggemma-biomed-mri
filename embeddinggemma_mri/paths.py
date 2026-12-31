"""Where the study scripts read data and models and write their outputs.

Every location comes from one of three environment variables, with defaults
relative to the repository root:

  MRI_EVAL_DATA_DIR    raw datasets: ixi/, sunnybrook/, mrart/       (default ./data)
  MRI_EVAL_MODELS_DIR  local model folders (see data/README.md)       (default $MRI_EVAL_DATA_DIR/models)
  MRI_EVAL_OUT_DIR     prepared images, embeddings, logs and results  (default ./outputs)

This module has no third-party imports, so the CPU-only analysis scripts can use
it without loading torch.
"""
import os

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.abspath(os.environ.get("MRI_EVAL_DATA_DIR", os.path.join(REPO_DIR, "data")))
MODELS_DIR = os.path.abspath(os.environ.get("MRI_EVAL_MODELS_DIR", os.path.join(DATA_DIR, "models")))
OUT_DIR = os.path.abspath(os.environ.get("MRI_EVAL_OUT_DIR", os.path.join(REPO_DIR, "outputs")))
METHOD_DIR = os.path.join(REPO_DIR, "method")
MRART_SUBJECTS = os.path.join(REPO_DIR, "data", "mrart_subjects.txt")
