"""Locations of the data and model files, independent of the working directory."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INTENTS_PATH = ROOT / "data" / "intents.json"
EVALUATION_PATH = ROOT / "data" / "evaluation.json"
MODEL_DIR = ROOT / "models"
LIBRARY_PATH = ROOT / "data" / "library.json.gz"
CONDITIONS_PATH = ROOT / "data" / "conditions.json"
