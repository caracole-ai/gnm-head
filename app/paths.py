"""Chemins du projet. Tout vit à côté du code, donc sur le SSD."""

import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
CAPTURES_DIR = ROOT / "captures"
STATIC_DIR = ROOT / "app" / "static"

# Noms des fichiers d'une capture (dossier captures/<id>/).
SOURCE_VIDEO = "source.mp4"
PARAMS_FILE = "capture.npz"
STATUS_FILE = "status.json"
LOG_FILE = "capture.log"

# GNM lit cette variable pour ranger les poids téléchargés ; sans elle ils
# partiraient dans ~/.cache, sur le disque interne.
os.environ.setdefault("GNM_CACHE_DIR", str(MODELS_DIR))
