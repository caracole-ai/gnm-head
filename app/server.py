"""Serveur local de l'interface GNM Head.

Le navigateur envoie un vecteur de paramètres par WebSocket et reçoit les
sommets du maillage ; le modèle reste côté Python (NumPy), le navigateur ne
fait qu'afficher.
"""

import asyncio
import json
import re
import shutil
import subprocess
import sys
import time

from app import paths  # Fixe GNM_CACHE_DIR : à importer avant gnm.

from fastapi import FastAPI
from fastapi import File
from fastapi import Form
from fastapi import HTTPException
from fastapi import UploadFile
from fastapi import WebSocket
from fastapi import WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from gnm.shape import gnm_numpy
from gnm.shape import semantic_sampler
import numpy as np

MODEL = gnm_numpy.GNM.from_remote(
    version=gnm_numpy.GNMMajorVersion.V4,
    variant=gnm_numpy.GNMVariant.HEAD,
)
# Les décodeurs sémantiques ne sont livrés que pour la v3 ; les bases
# d'identité et d'expression de la tête sont inchangées entre v3.0 et v4.0
# (vendor/gnm/gnm/shape/README.md, « Model Parameters »).
_SAMPLER_VERSION = gnm_numpy.GNMMajorVersion.V3
EXPRESSION_SAMPLER = semantic_sampler.ExpressionSampler.from_local(
    _SAMPLER_VERSION
)
IDENTITY_SAMPLER = semantic_sampler.IdentitySampler.from_local(_SAMPLER_VERSION)

# Vecteur échangé avec le navigateur, en float32 :
# [identité | expression | rotations (articulations × 3) | translation (3)].
ID_DIM = MODEL.identity_dim
EXPR_DIM = MODEL.expression_dim
ROT_DIM = MODEL.num_joints * 3
PARAM_SIZE = ID_DIM + EXPR_DIM + ROT_DIM + 3
# Une image de capture : le même vecteur sans l'identité, partagée.
FRAME_SIZE = PARAM_SIZE - ID_DIM

# Classes de sommets pour la couleur, de la plus spécifique à la plus large :
# un sommet prend la première classe dont il fait partie.
# `eye_exteriors` est la coque transparente (cornée) posée devant l'iris.
VERTEX_CLASSES = (
    "eye_exteriors", "pupils", "irises", "scleras", "teeth", "gums", "tongue",
    "mouth_sock", "skin",
)

_CAPTURE_ID = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_VIDEO_SUFFIXES = frozenset({".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"})
_RUNNING_STAGES = frozenset({"normalisation", "ajustement"})

# Une seule capture à la fois : le pipeline charge ~3,5 Go de modèles.
_running: dict = {"id": None, "process": None}

app = FastAPI(title="GNM Head")


def _groups(names) -> list[dict]:
  """Regroupe des noms `prefixe_NNN` consécutifs en plages (nom, début, n)."""
  groups: list[dict] = []
  for index, name in enumerate(names):
    prefix = str(name).rsplit("_", 1)[0]
    if groups and groups[-1]["name"] == prefix:
      groups[-1]["count"] += 1
    else:
      groups.append({"name": prefix, "start": index, "count": 1})
  return groups


def _vertex_classes() -> np.ndarray:
  classes = np.full(MODEL.num_vertices, len(VERTEX_CLASSES) - 1, np.uint8)
  for index in reversed(range(len(VERTEX_CLASSES))):
    classes[MODEL.vertex_group_indices(VERTEX_CLASSES[index])] = index
  return classes


def _evaluate(params: np.ndarray) -> bytes:
  identity, expression, rotations, translation = np.split(
      params, np.cumsum([ID_DIM, EXPR_DIM, ROT_DIM])
  )
  vertices = MODEL(
      identity, expression, rotations.reshape(MODEL.num_joints, 3), translation
  )
  return np.asarray(vertices, np.float32).tobytes()


@app.get("/api/meta")
def meta() -> dict:
  return {
      "num_vertices": MODEL.num_vertices,
      "identity": {"dim": ID_DIM, "groups": _groups(MODEL.identity_names)},
      "expression": {"dim": EXPR_DIM, "groups": _groups(MODEL.expression_names)},
      "joints": [str(name) for name in MODEL.joint_names],
      "root_joint": int(np.flatnonzero(MODEL.joint_parent_indices < 0)[0]),
      "vertex_classes": VERTEX_CLASSES,
      "expressions": [e.name.lower() for e in semantic_sampler.Expression],
      "genders": [g.name.lower() for g in semantic_sampler.Gender],
      "ethnicities": [e.name.lower() for e in semantic_sampler.Ethnicity],
  }


@app.get("/api/triangles")
def triangles() -> Response:
  return Response(
      np.asarray(MODEL.triangles, np.uint32).tobytes(),
      media_type="application/octet-stream",
  )


@app.get("/api/vertex_classes")
def vertex_classes() -> Response:
  return Response(
      _vertex_classes().tobytes(), media_type="application/octet-stream"
  )


@app.get("/api/sample/expression/{label}")
def sample_expression(label: str) -> list[float]:
  try:
    expression = semantic_sampler.Expression[label.upper()]
  except KeyError as error:
    raise HTTPException(404, f"expression inconnue : {label}") from error
  return EXPRESSION_SAMPLER.sample_expression(expression)[0].tolist()


@app.get("/api/sample/identity")
def sample_identity(
    gender: str | None = None, ethnicity: str | None = None
) -> list[float]:
  if gender is None and ethnicity is None:
    return IDENTITY_SAMPLER.randomize_identities(1)[0].tolist()
  try:
    gender_class = semantic_sampler.Gender[(gender or "").upper()]
    ethnicity_class = semantic_sampler.Ethnicity[(ethnicity or "").upper()]
  except KeyError as error:
    raise HTTPException(
        422, "gender et ethnicity vont ensemble, ou aucun des deux"
    ) from error
  return IDENTITY_SAMPLER.sample_identity(gender_class, ethnicity_class)[
      0
  ].tolist()


@app.websocket("/ws")
async def evaluate_socket(socket: WebSocket) -> None:
  await socket.accept()
  try:
    while True:
      params = np.frombuffer(await socket.receive_bytes(), np.float32)
      if params.size != PARAM_SIZE:
        await socket.close(code=1003, reason=f"attendu {PARAM_SIZE} float32")
        return
      await socket.send_bytes(await asyncio.to_thread(_evaluate, params))
  except WebSocketDisconnect:
    pass


def _capture_dir(capture_id: str):
  if not _CAPTURE_ID.match(capture_id):
    raise HTTPException(404, "capture inconnue")
  directory = paths.CAPTURES_DIR / capture_id
  if not (directory / paths.STATUS_FILE).is_file():
    raise HTTPException(404, "capture inconnue")
  return directory


def _is_running(capture_id: str) -> bool:
  process = _running["process"]
  return (
      _running["id"] == capture_id
      and process is not None
      and process.poll() is None
  )


def _last_log_line(directory) -> str:
  log = directory / paths.LOG_FILE
  if not log.is_file():
    return ""
  with log.open("rb") as handle:
    handle.seek(max(0, log.stat().st_size - 4000))
    tail = handle.read().decode("utf-8", "replace")
  lines = [line.strip() for line in re.split(r"[\r\n]+", tail) if line.strip()]
  return lines[-1][-200:] if lines else ""


def _describe(directory) -> dict:
  status = json.loads((directory / paths.STATUS_FILE).read_text())
  info = {"id": directory.name, **status}
  if status["stage"] in _RUNNING_STAGES:
    if _is_running(directory.name):
      info["progress"] = _last_log_line(directory)
    else:
      # Le processus n'existe plus (serveur relancé, plantage brutal) alors
      # que le statut n'a jamais atteint un état final.
      info["stage"] = "interrompue"
  elif status["stage"] == "erreur":
    info["progress"] = _last_log_line(directory)
  return info


@app.get("/api/captures")
def list_captures() -> list[dict]:
  if not paths.CAPTURES_DIR.is_dir():
    return []
  captures = [
      _describe(directory)
      for directory in paths.CAPTURES_DIR.iterdir()
      if (directory / paths.STATUS_FILE).is_file()
  ]
  return sorted(captures, key=lambda c: c["updated"], reverse=True)


@app.post("/api/captures", status_code=202)
def create_capture(
    video: UploadFile = File(...),
    name: str = Form(""),
    max_seconds: float | None = Form(None),
) -> dict:
  if _running["process"] is not None and _running["process"].poll() is None:
    raise HTTPException(409, f"capture « {_running['id']} » déjà en cours")
  suffix = "." + (video.filename or "").rsplit(".", 1)[-1].lower()
  if suffix not in _VIDEO_SUFFIXES:
    raise HTTPException(
        415, f"format non pris en charge ({suffix}) : "
        + ", ".join(sorted(_VIDEO_SUFFIXES))
    )
  if max_seconds is not None and max_seconds <= 0:
    raise HTTPException(422, "max_seconds doit être positif")

  slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "capture"
  capture_id = f"{slug}-{time.strftime('%Y%m%d-%H%M%S')}"
  directory = paths.CAPTURES_DIR / capture_id
  directory.mkdir(parents=True)
  # L'original est conservé tel quel : la vidéo de travail est réduite.
  original = directory / f"original{suffix}"
  with original.open("wb") as handle:
    shutil.copyfileobj(video.file, handle)

  command = [
      sys.executable, "-m", "app.capture",
      "--input", str(original), "--out", str(directory),
  ]
  if max_seconds is not None:
    command += ["--max-seconds", str(max_seconds)]
  # Statut écrit avant le lancement : la capture apparaît tout de suite.
  (directory / paths.STATUS_FILE).write_text(
      json.dumps({"stage": "normalisation", "updated": time.time()})
  )
  with (directory / paths.LOG_FILE).open("wb") as log:
    _running["process"] = subprocess.Popen(
        command, cwd=paths.ROOT, stdout=log, stderr=subprocess.STDOUT
    )
  _running["id"] = capture_id
  return {"id": capture_id}


@app.get("/api/captures/{capture_id}/params")
def capture_params(capture_id: str) -> Response:
  """Identité, puis une ligne [expression | rotations | translation] par image."""
  params_file = _capture_dir(capture_id) / paths.PARAMS_FILE
  if not params_file.is_file():
    raise HTTPException(409, "capture pas encore terminée")
  data = np.load(params_file)
  frames = data["expression"].shape[0]
  per_frame = np.concatenate(
      [
          data["expression"],
          data["rotations"].reshape(frames, ROT_DIM),
          data["translation"],
      ],
      axis=1,
  )
  assert per_frame.shape[1] == FRAME_SIZE, per_frame.shape
  payload = np.concatenate([data["identity"], per_frame.ravel()])
  return Response(
      payload.astype(np.float32).tobytes(),
      media_type="application/octet-stream",
  )


@app.get("/api/captures/{capture_id}/video")
def capture_video(capture_id: str) -> FileResponse:
  return FileResponse(
      _capture_dir(capture_id) / paths.SOURCE_VIDEO, media_type="video/mp4"
  )


@app.get("/")
def index() -> FileResponse:
  return FileResponse(paths.STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=paths.STATIC_DIR), name="static")
