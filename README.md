# gnmHead

Interface locale pour [GNM Head](https://google.github.io/GNM/head/index.html),
le modèle paramétrique de tête de Google (Apache 2.0), et pour capturer les
expressions d'une vidéo de visage sous forme de paramètres rejouables.

## Lancer

```sh
./run.sh
```

Puis ouvrir <http://127.0.0.1:8791>. Le port se change avec `GNM_PORT`
(`GNM_PORT=9000 ./run.sh`), l'adresse d'écoute avec `GNM_HOST`.

## Ce que fait l'interface

- **Visage** : les 253 paramètres d'identité (tête, yeux, dents), et un tirage
  de visage au hasard ou par genre et origine.
- **Expression** : les 383 paramètres d'expression (œil gauche, œil droit, bas
  du visage, langue, pupilles), et 20 expressions prêtes (sourire, surprise,
  clin d'œil…).
- **Pose** : rotation du cou, de la tête et de chaque œil.
- **Captures** : dépôt d'une vidéo de visage, ajustement du modèle dessus,
  puis relecture synchronisée avec la vidéo. « Visage capturé » décoché, les
  expressions capturées se rejouent sur le visage réglé dans l'onglet Visage.

Double-clic sur un curseur : retour à zéro.

## Capturer une vidéo

Filmer le visage de face, bien éclairé, une seule personne à l'image. Deux
entrées dans l'onglet Captures :

- **Depuis un fichier** : déposer la vidéo (AirDrop depuis le téléphone, par
  exemple). Formats : mp4, mov, m4v, mkv, avi, webm.
- **Depuis la webcam** : « Ouvrir la webcam », cadrer, « Enregistrer », puis
  « Arrêter et lancer la capture ». L'aperçu est en miroir, l'enregistrement
  ne l'est pas. Image seule, sans le son. Fermer la webcam pendant
  l'enregistrement jette la prise. Le navigateur ne donne accès à la caméra
  que si la page est ouverte par `127.0.0.1` ou `localhost`.

La vidéo est réduite à 960 px de côté et 30 images par seconde au plus avant
l'analyse ; l'original est conservé. Une seule capture tourne à la fois.

Le calcul est long. Mesuré sur le Mac (M4, 16 Go) avec les vidéos d'exemple de
Google : 6 min pour 30 images, 17 min pour 100 images (cette dernière sans le
GPU). Par extrapolation, compter de l'ordre de 5 s par image, soit 25 min pour
10 s filmées à 30 images par seconde. Le champ « Limiter à » permet de ne
traiter que le début de la vidéo.

Le calcul occupe environ 6 Go de mémoire. Si le Mac est déjà chargé, macOS
compense en écrivant de la mémoire d'échange sur le disque interne ; cet espace
est rendu ensuite.

En ligne de commande, sans l'interface :

```sh
.venv/bin/python -m app.capture --input ma_video.mov --out captures/ma-capture
```

### Contenu d'une capture

`captures/<nom>/` :

| Fichier | Contenu |
| --- | --- |
| `original.*` | la vidéo déposée, intacte |
| `source.mp4` | la vidéo de travail (H.264, réduite) |
| `capture.npz` | les paramètres ajustés, voir ci-dessous |
| `status.json` | étape en cours, nombre d'images, cadence, durée du calcul |
| `capture.log` | journal du calcul |

`capture.npz` (NumPy, `F` = nombre d'images) :

| Clé | Forme | Sens |
| --- | --- | --- |
| `identity` | `(253,)` | forme du visage, commune à toute la vidéo |
| `expression` | `(F, 383)` | expression de chaque image |
| `rotations` | `(F, 4, 3)` | cou, tête, œil gauche, œil droit, en axe-angle |
| `translation` | `(F, 3)` | position de la tête devant la caméra |
| `fps` | scalaire | cadence de `source.mp4` |
| `camera_*` | brut | caméra estimée par l'ajusteur |

La pose est exprimée dans le repère de la caméra (y vers le bas, z vers
l'avant) : pour un visage de face, la rotation du cou vaut à peu près un
demi-tour autour de x. L'interface compose ce demi-tour à la relecture
(`cameraToView` dans `app/static/app.js`) et ignore la translation.

Ces tableaux se passent tels quels au modèle :

```python
from app import paths  # range les poids sur le SSD
from gnm.shape import gnm_numpy
import numpy as np

gnm = gnm_numpy.GNM.from_remote(
    version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD
)
c = np.load("captures/ma-capture/capture.npz")
sommets = gnm(c["identity"], c["expression"][0], c["rotations"][0], c["translation"][0])
```

## Où sont les choses

Tout est dans ce dossier, donc sur le SSD :

| Dossier | Contenu | Taille |
| --- | --- | --- |
| `app/` | serveur (`server.py`), capture (`capture.py`), page (`static/`) | petit |
| `vendor/gnm/` | dépôt `google/gnm` (sous-module git), installé en mode éditable | 92 Mo |
| `.venv/` | environnement Python 3.12 | 2 Go |
| `.cache/uv/` | cache d'installation (supprimable) | 2 Go |
| `models/` | poids GNM Head et modèles de prédiction | 3,3 Go |
| `captures/` | les captures | variable |

Le dépôt git ne contient que `app/`, `run.sh`, ce README, `requirements.txt`
et la capture d'exemple `captures/exemple-google/`. `.venv/`, `.cache/`, `models/` et les autres
captures restent hors du dépôt (`.gitignore`).

## Installer sur une autre machine

Il faut `git`, [`uv`](https://docs.astral.sh/uv/) et `ffmpeg` (`brew install
uv ffmpeg` sur Mac).

```sh
git clone --recurse-submodules https://github.com/caracole-ai/gnm-head.git
cd gnm-head
export UV_CACHE_DIR="$PWD/.cache/uv"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt -e "vendor/gnm[predict]"
./run.sh
```

`requirements.txt` fige les versions installées sur le Mac d'origine. Les
poids (3,3 Go) se retéléchargent seuls dans `models/` au premier lancement
(`app/paths.py` fixe `GNM_CACHE_DIR`) ; le premier démarrage et la première
capture sont donc plus lents.
