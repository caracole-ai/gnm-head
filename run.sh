#!/bin/sh
# Lance l'interface GNM Head. L'adresse à ouvrir s'affiche au démarrage.
set -eu
cd "$(dirname "$0")"
exec .venv/bin/python -m uvicorn app.server:app --host "${GNM_HOST:-127.0.0.1}" --port "${GNM_PORT:-8791}"
