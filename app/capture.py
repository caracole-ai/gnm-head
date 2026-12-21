"""Convertit une vidéo de visage en paramètres GNM Head.

Reprend le pipeline de `gnm/prediction/examples/fit_gnm_to_video.py` (suivi du
visage, repères denses, GMR, puis ajusteur à identité partagée et lissage
temporel) sans le rendu Mitsuba : la sortie est un fichier de paramètres que
l'interface rejoue.

Usage :
  python -m app.capture --input ma_video.mov --out captures/ma_capture
"""

import argparse
import json
import pathlib
import subprocess
import time

import numpy as np

from app import paths

# Côté le plus long de la vidéo de travail, en pixels. Les modèles recadrent le
# visage de toute façon ; au-delà, on ne fait que remplir la mémoire (une image
# 4K pèse 25 Mo décodée, et le pipeline les charge toutes).
MAX_SIDE = 960
MAX_FPS = 30.0

# Les réseaux de repères et de régression tournent sur le GPU (Metal) : mesuré
# sur le M4 à 0,64 s par inférence de repères, contre 1,02 s avec le réglage
# CPU par défaut et 0,70 s sur 8 fils, pour des repères identiques à 0,06 pixel
# près.
ACCELERATOR = "gpu"

STAGES = ("normalisation", "ajustement", "termine", "erreur")


def write_status(out_dir: pathlib.Path, stage: str, **extra) -> None:
  assert stage in STAGES, stage
  status = {"stage": stage, "updated": time.time(), **extra}
  tmp = out_dir / (paths.STATUS_FILE + ".tmp")
  tmp.write_text(json.dumps(status))
  tmp.replace(out_dir / paths.STATUS_FILE)


def probe_fps(video: pathlib.Path) -> float:
  out = subprocess.run(
      ["ffprobe", "-v", "error", "-select_streams", "v:0",
       "-show_entries", "stream=avg_frame_rate", "-of", "csv=p=0", str(video)],
      check=True, capture_output=True, text=True,
  ).stdout.strip()
  num, _, den = out.partition("/")
  # Un enregistrement de navigateur (WebM sans durée) peut sortir « 0/0 » :
  # la cadence cible sert alors de référence, le filtre `fps` recale les images
  # sur leurs horodatages de toute façon.
  if not num or float(num) <= 0 or float(den or 1) <= 0:
    return MAX_FPS
  return float(num) / float(den or 1)


def normalize_video(
    src: pathlib.Path, dst: pathlib.Path, max_seconds: float | None
) -> float:
  """Réencode en H.264 lisible par le navigateur, taille et cadence bornées.

  ffmpeg applique au passage la rotation des vidéos de smartphone. Renvoie la
  cadence de la vidéo produite.
  """
  fps = min(probe_fps(src), MAX_FPS)
  scale = (
      f"scale='if(gt(iw,ih),min({MAX_SIDE},iw),-2)'"
      f":'if(gt(iw,ih),-2,min({MAX_SIDE},ih))'"
  )
  cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src)]
  if max_seconds is not None:
    cmd += ["-t", str(max_seconds)]
  cmd += [
      "-vf", f"{scale},fps={fps}",
      "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
      "-c:a", "aac", "-movflags", "+faststart", str(dst),
  ]
  subprocess.run(cmd, check=True)
  return fps


def fit_video(video: pathlib.Path) -> dict[str, np.ndarray]:
  """Ajuste GNM Head sur la vidéo et renvoie les paramètres par image."""
  # Imports lourds (TensorFlow Lite, JAX) gardés ici pour que `--help` et les
  # erreurs d'arguments restent instantanés.
  from gnm.prediction import gnm_loader
  from gnm.prediction.fitter import collection as collection_module
  from gnm.prediction.fitter import first_order_fitter
  from gnm.prediction.fitter import forward
  from gnm.prediction.fitter import parameters as parameters_module
  from gnm.prediction.fitter import sample_data_loader
  from gnm.prediction.fitter.losses import face_losses
  from gnm.prediction.fitter.processors import box as box_processor
  from gnm.prediction.fitter.processors import gmr as gmr_processor
  from gnm.prediction.fitter.processors import intrinsics
  from gnm.prediction.fitter.processors import landmark_weights
  from gnm.prediction.fitter.processors import landmarks as landmarks_processor
  from gnm.prediction.fitter.processors import pipeline as pipeline_module
  from gnm.prediction.fitter.processors import pnp_initializer
  from gnm.prediction.fitter.scenarios import collection_builder
  from gnm.prediction.fitter.scenarios import presets
  from gnm.prediction.fitter.scenarios import scenario
  from gnm.prediction.models import catalog
  from gnm.prediction.predictors import gmr
  from gnm.prediction.predictors import landmarks
  from gnm.prediction.predictors.detectors import sliding_window_detector
  from gnm.prediction.predictors.trackers import landmark_tracker
  from gnm.shape import gnm_jax
  from gnm.shape import gnm_numpy

  version = gnm_numpy.GNMMajorVersion.V4
  variant = gnm_numpy.GNMVariant.HEAD

  sample = sample_data_loader.load_sample(str(video))
  landmark_model = landmarks.LandmarkModel.from_remote(
      version=version, variant=variant,
      preset=catalog.LandmarkModelPreset.VIT_LARGE,
      accelerator=ACCELERATOR,
  )
  gmr_model = gmr.GMRModel.from_remote(
      version=version, variant=variant,
      preset=catalog.GMRModelPreset.VIT_LARGE,
      signature="inference_with_camera_to_image",
      accelerator=ACCELERATOR,
  )
  gnm_np = gnm_loader.load_gnm_from_remote(
      gnm_numpy.GNM, version=version, variant=variant
  )
  gnm_jnp = gnm_jax.GNM.from_gnm(gnm_np)

  detector = sliding_window_detector.SlidingWindowDetector(model=landmark_model)
  tracker = landmark_tracker.LandmarkTracker(
      model=landmark_model, detector=detector, verbose=True
  )
  builder = collection_builder.CollectionBuilder.from_scenario(
      scenario.Scenario.SINGLE_PERSON_VIDEO,
      gnm_np=gnm_np,
      image_processor=sample.image_processor,
  )
  fitter = first_order_fitter.FirstOrderFitter(
      stages=presets.video_preset(),
      forward_fn=lambda parameters, collection: (
          forward.landmark_fitting_forward(
              gnm_jnp=gnm_jnp, parameters=parameters, collection=collection
          )
      ),
      losses=face_losses.build_face_loss(gnm_np=gnm_np),
      verbose=True,
  )
  pipeline = pipeline_module.ProcessorPipeline(
      processors=(
          builder.processors[0],
          box_processor.DetectorTrackerBoxProcessor(tracker=tracker),
          landmarks_processor.DenseLandmarksProcessor(
              model=landmark_model, refinement_steps=1
          ),
          *builder.processors[1:],
          landmark_weights.OutOfFrameWeightsProcessor(),
          intrinsics.IntrinsicsFromImageSizeProcessor(),
          gmr_processor.GMRProcessor(model=gmr_model, gnm_np=gnm_np),
          pnp_initializer.GNMPnPInitializer(gnm_np=gnm_np),
          fitter,
      )
  )
  _, fitted = pipeline.process(
      collection_module.Collection(), parameters_module.FittingParameters()
  )

  # Les valeurs sortent en (personnes, images, vues, ...) ; une seule personne
  # et une seule vue ici, donc on aplatit vers (images, ...).
  values = fitted.gnm.as_dict(broadcast_identity=False)
  camera = fitted.camera
  return {
      "identity": np.asarray(values["identity"], np.float32).reshape(
          -1, gnm_np.identity_dim
      )[0],
      "expression": np.asarray(values["expression"], np.float32).reshape(
          -1, gnm_np.expression_dim
      ),
      "rotations": np.asarray(values["rotations"], np.float32).reshape(
          -1, gnm_np.num_joints, 3
      ),
      "translation": np.asarray(values["translation"], np.float32).reshape(
          -1, 3
      ),
      # Caméra estimée, gardée brute pour pouvoir reprojeter sur la vidéo.
      "camera_rotation": np.asarray(camera.rotation.value, np.float32),
      "camera_position": np.asarray(camera.position.value, np.float32),
      "camera_focal_length": np.asarray(camera.focal_length.value, np.float32),
      "camera_principal_point": np.asarray(
          camera.principal_point.value, np.float32
      ),
      "camera_image_size": np.asarray(camera.image_size.value, np.float32),
  }


def run(src: pathlib.Path, out_dir: pathlib.Path, max_seconds: float | None):
  out_dir.mkdir(parents=True, exist_ok=True)
  started = time.time()
  try:
    write_status(out_dir, "normalisation")
    video = out_dir / paths.SOURCE_VIDEO
    try:
      fps = normalize_video(src, video, max_seconds)
    except subprocess.CalledProcessError as error:
      raise ValueError(
          f"vidéo illisible : ffmpeg n'a pas pu décoder {src.name}"
      ) from error

    # Chargement des modèles, suivi puis ajustement : le détail de l'avancement
    # est dans le journal (barres tqdm).
    write_status(out_dir, "ajustement")
    params = fit_video(video)

    np.savez_compressed(out_dir / paths.PARAMS_FILE, fps=np.float32(fps), **params)
    write_status(
        out_dir, "termine",
        frames=int(params["expression"].shape[0]),
        fps=fps,
        seconds=round(time.time() - started, 1),
    )
  except Exception as error:  # pylint: disable=broad-exception-caught
    write_status(out_dir, "erreur", message=f"{type(error).__name__}: {error}")
    raise


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("--input", required=True, type=pathlib.Path)
  parser.add_argument("--out", required=True, type=pathlib.Path)
  parser.add_argument("--max-seconds", type=float, default=None)
  args = parser.parse_args()
  if not args.input.is_file():
    parser.error(f"vidéo introuvable : {args.input}")
  run(args.input, args.out, args.max_seconds)


if __name__ == "__main__":
  main()
