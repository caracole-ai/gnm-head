import * as THREE from 'three';
import { OrbitControls } from '/static/vendor/OrbitControls.js';

const $ = (id) => document.getElementById(id);
const json = (url) => fetch(url).then((r) => {
  if (!r.ok) throw new Error(`${url} : ${r.status}`);
  return r.json();
});
const bytes = (url) => fetch(url).then((r) => {
  if (!r.ok) throw new Error(`${url} : ${r.status}`);
  return r.arrayBuffer();
});

// Curseurs affichés d'emblée par groupe ; les composantes sont triées par
// importance décroissante, les premières font l'essentiel de la forme.
const SLIDERS_PER_PAGE = 12;
const RANGE = { identity: 4, expression: 3, pose: 0.7 };
const AXES = ['x', 'y', 'z'];
const POLL_MS = 2000;
const RECONNECT_MS = 1000;

// Couleur par classe de sommets (ordre donné par /api/meta).
const CLASS_COLORS = {
  eye_exteriors: 0xffffff, pupils: 0x0b0a09, irises: 0x5b4a3a, scleras: 0xe9e4da, teeth: 0xe6e0d2,
  gums: 0xb5606a, tongue: 0xc0626c, mouth_sock: 0x6e2f36, skin: 0xc8b6a4,
};

const GROUP_LABELS = {
  head: 'Tête', eyes: 'Yeux', teeth: 'Dents',
  left_eye_region: 'Œil gauche', right_eye_region: 'Œil droit',
  lower_face_region: 'Bas du visage', tongue: 'Langue', pupils: 'Pupilles',
  neck: 'Cou', left_eye: 'Œil gauche', right_eye: 'Œil droit',
};
const label = (name) => GROUP_LABELS[name] ?? name.replaceAll('_', ' ');

const meta = await json('/api/meta');
const ID = meta.identity.dim;
const EXPR = meta.expression.dim;
const ROT = meta.joints.length * 3;
const OFFSET = { identity: 0, expression: ID, pose: ID + EXPR, translation: ID + EXPR + ROT };
const FRAME_SIZE = EXPR + ROT + 3;
// Articulations qui orientent la tête entière (les yeux gardent leur regard).
const HEAD_JOINTS = meta.joints.flatMap((name, i) => (name.includes('eye') ? [] : [i]));

const params = new Float32Array(ID + EXPR + ROT + 3);

// ---------------------------------------------------------------- vue 3D --

const canvas = $('view');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x121110);
const camera = new THREE.PerspectiveCamera(28, 1, 0.01, 10);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;

scene.add(new THREE.HemisphereLight(0xfff4e6, 0x2a2622, 0.9));
const key = new THREE.DirectionalLight(0xffffff, 2.2);
key.position.set(0.5, 0.7, 1);
const rim = new THREE.DirectionalLight(0xbfd4ff, 1.1);
rim.position.set(-0.8, 0.3, -0.9);
scene.add(key, rim);

const geometry = new THREE.BufferGeometry();
const positions = new Float32Array(meta.num_vertices * 3);
geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3).setUsage(THREE.DynamicDrawUsage));
{
  const [triangles, classes] = await Promise.all([bytes('/api/triangles'), bytes('/api/vertex_classes')]);
  const vertexClass = new Uint8Array(classes);
  // La cornée recouvre l'iris : ses triangles vont en fin d'index, dans un
  // second groupe rendu transparent, sinon l'œil paraît aveugle.
  const cornea = meta.vertex_classes.indexOf('eye_exteriors');
  const all = new Uint32Array(triangles);
  const opaque = [];
  const glass = [];
  for (let t = 0; t < all.length; t += 3) {
    (vertexClass[all[t]] === cornea ? glass : opaque).push(all[t], all[t + 1], all[t + 2]);
  }
  geometry.setIndex(new THREE.BufferAttribute(new Uint32Array([...opaque, ...glass]), 1));
  geometry.addGroup(0, opaque.length, 0);
  geometry.addGroup(opaque.length, glass.length, 1);
  const palette = meta.vertex_classes.map((name) => new THREE.Color(CLASS_COLORS[name]));
  const colors = new Float32Array(meta.num_vertices * 3);
  vertexClass.forEach((cls, i) => palette[cls].toArray(colors, i * 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
}
const mesh = new THREE.Mesh(geometry, [
  new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.62, metalness: 0 }),
  new THREE.MeshStandardMaterial({ transparent: true, opacity: 0.12, roughness: 0.05, depthWrite: false }),
]);
scene.add(mesh);

let framed = false;
function frameCamera() {
  geometry.computeBoundingSphere();
  const { center, radius } = geometry.boundingSphere;
  controls.target.copy(center);
  const distance = radius / Math.sin(THREE.MathUtils.degToRad(camera.fov / 2)) * 1.05;
  camera.position.set(center.x, center.y, center.z + distance);
  controls.update();
  framed = true;
}

function resize() {
  const { clientWidth: w, clientHeight: h } = canvas.parentElement;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(canvas.parentElement);
resize();

// ------------------------------------------------ liaison avec le modèle --

// Une seule requête en vol : si les paramètres changent pendant le calcul, on
// renvoie le dernier état à la réponse au lieu d'empiler les intermédiaires.
let socket = null;
let awaiting = false;
let dirty = true;

function evaluate() {
  dirty = true;
  if (!socket || socket.readyState !== WebSocket.OPEN || awaiting) return;
  awaiting = true;
  dirty = false;
  socket.send(params);
}

function connect() {
  socket = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`);
  socket.binaryType = 'arraybuffer';
  socket.onopen = () => {
    $('link').classList.add('ok');
    $('link-text').textContent = 'modèle prêt';
    awaiting = false;
    evaluate();
  };
  socket.onmessage = (event) => {
    awaiting = false;
    positions.set(new Float32Array(event.data));
    geometry.attributes.position.needsUpdate = true;
    geometry.computeVertexNormals();
    if (!framed) frameCamera();
    if (dirty) evaluate();
  };
  socket.onclose = () => {
    $('link').classList.remove('ok');
    $('link-text').textContent = 'serveur injoignable';
    setTimeout(connect, RECONNECT_MS);
  };
}
connect();

// --------------------------------------------------------------- curseurs --

// Curseurs créés, par index dans `params`, pour les resynchroniser quand les
// valeurs changent sans passer par eux (tirage, capture, remise à zéro).
const sliders = new Map();

function addSlider(parent, index, text, range, named) {
  const row = document.createElement('label');
  row.className = named ? 'row named' : 'row';
  const name = document.createElement('span');
  name.textContent = text;
  const input = document.createElement('input');
  input.type = 'range';
  input.min = -range;
  input.max = range;
  input.step = range / 200;
  const value = document.createElement('output');
  const show = () => {
    input.value = params[index];
    value.textContent = params[index].toFixed(2);
  };
  input.addEventListener('input', () => {
    params[index] = Number(input.value);
    value.textContent = params[index].toFixed(2);
    evaluate();
  });
  input.addEventListener('dblclick', () => {
    params[index] = 0;
    show();
    evaluate();
  });
  show();
  row.append(name, input, value);
  parent.append(row);
  sliders.set(index, show);
}

function syncSliders() {
  for (const show of sliders.values()) show();
}

function buildGroups(container, groups, offset, range) {
  groups.forEach((group, groupIndex) => {
    const details = document.createElement('details');
    details.open = groupIndex === 0;
    const summary = document.createElement('summary');
    summary.append(label(group.name));
    const count = document.createElement('small');
    count.textContent = group.count;
    summary.append(count);
    const body = document.createElement('div');
    details.append(summary, body);
    container.append(details);

    let shown = 0;
    const more = document.createElement('button');
    more.type = 'button';
    more.className = 'more quiet';
    const showMore = () => {
      const until = Math.min(group.count, shown + SLIDERS_PER_PAGE);
      for (; shown < until; shown++) {
        const row = document.createDocumentFragment();
        addSlider(row, offset + group.start + shown, String(shown).padStart(3, '0'), range, false);
        body.insertBefore(row, more);
      }
      more.hidden = shown >= group.count;
      more.textContent = `Afficher ${Math.min(SLIDERS_PER_PAGE, group.count - shown)} de plus`;
    };
    more.addEventListener('click', showMore);
    body.append(more);
    showMore();
  });
}

buildGroups($('identity-sliders'), meta.identity.groups, OFFSET.identity, RANGE.identity);
buildGroups($('expression-sliders'), meta.expression.groups, OFFSET.expression, RANGE.expression);

meta.joints.forEach((joint, jointIndex) => {
  const details = document.createElement('details');
  details.open = true;
  const summary = document.createElement('summary');
  summary.textContent = label(joint);
  const body = document.createElement('div');
  AXES.forEach((axis, axisIndex) => {
    addSlider(body, OFFSET.pose + jointIndex * 3 + axisIndex, `rot. ${axis}`, RANGE.pose, true);
  });
  details.append(summary, body);
  $('pose-sliders').append(details);
});

function setRange(offset, values) {
  params.set(values, offset);
  syncSliders();
  evaluate();
}
const zeros = (n) => new Float32Array(n);

// ------------------------------------------------------- visage, expression --

function fillSelect(select, placeholder, names) {
  select.append(new Option(placeholder, ''));
  for (const name of names) select.append(new Option(label(name), name));
}
fillSelect($('gender'), 'Genre : au hasard', meta.genders);
fillSelect($('ethnicity'), 'Origine : au hasard', meta.ethnicities);

$('sample-identity').addEventListener('click', async () => {
  // Le tirage ciblé demande les deux critères ; un seul choisi, l'autre est
  // tiré ici pour ne pas ignorer en silence celui que l'on a réglé.
  const pick = (select, names) => select.value || names[Math.floor(Math.random() * names.length)];
  const targeted = $('gender').value || $('ethnicity').value;
  const query = targeted
    ? `?gender=${pick($('gender'), meta.genders)}&ethnicity=${pick($('ethnicity'), meta.ethnicities)}`
    : '';
  setRange(OFFSET.identity, await json(`/api/sample/identity${query}`));
});
$('reset-identity').addEventListener('click', () => setRange(OFFSET.identity, zeros(ID)));

for (const name of meta.expressions) {
  const chip = document.createElement('button');
  chip.type = 'button';
  chip.textContent = label(name);
  chip.addEventListener('click', async () => {
    setRange(OFFSET.expression, await json(`/api/sample/expression/${name}`));
  });
  $('expression-presets').append(chip);
}
$('reset-expression').addEventListener('click', () => setRange(OFFSET.expression, zeros(EXPR)));
$('reset-pose').addEventListener('click', () => setRange(OFFSET.pose, zeros(ROT + 3)));

// ----------------------------------------------------------------- onglets --

for (const tab of document.querySelectorAll('[role="tab"]')) {
  tab.addEventListener('click', () => {
    for (const other of document.querySelectorAll('[role="tab"]')) {
      other.setAttribute('aria-selected', String(other === tab));
    }
    for (const panel of document.querySelectorAll('[data-panel]')) {
      panel.hidden = panel.dataset.panel !== tab.dataset.tab;
    }
  });
}

// ---------------------------------------------------------------- captures --

const STAGE_TEXT = {
  normalisation: 'préparation de la vidéo…',
  ajustement: 'ajustement en cours…',
  interrompue: 'interrompue',
  erreur: 'échec',
};
const RUNNING = new Set(['normalisation', 'ajustement']);

const clip = $('clip');
let loaded = null; // { id, fps, frames, identity, data, savedIdentity }
let shownFrame = -1;

// La capture exprime la rotation racine dans le repère de la caméra (y vers le
// bas, z vers l'avant) : une tête de face y vaut un demi-tour autour de x. La
// vue 3D a y vers le haut ; on compose donc ce demi-tour pour revenir à une
// rotation proche de zéro quand la tête regarde droit devant.
const HALF_TURN_X = new THREE.Quaternion(1, 0, 0, 0);
const rootRotation = new THREE.Quaternion();
const rootAxis = new THREE.Vector3();
function cameraToView(offset) {
  rootAxis.fromArray(params, offset);
  const angle = rootAxis.length();
  if (angle > 0) rootAxis.divideScalar(angle);
  rootRotation.setFromAxisAngle(rootAxis, angle).premultiply(HALF_TURN_X);
  // Demi-sphère w >= 0 : l'angle retrouvé reste dans [0, π].
  if (rootRotation.w < 0) rootRotation.set(-rootRotation.x, -rootRotation.y, -rootRotation.z, -rootRotation.w);
  const sinHalf = Math.hypot(rootRotation.x, rootRotation.y, rootRotation.z);
  const scale = sinHalf > 1e-8 ? (2 * Math.atan2(sinHalf, rootRotation.w)) / sinHalf : 0;
  params[offset] = rootRotation.x * scale;
  params[offset + 1] = rootRotation.y * scale;
  params[offset + 2] = rootRotation.z * scale;
}

function showFrame(frame) {
  if (!loaded) return;
  frame = Math.max(0, Math.min(loaded.frames - 1, frame));
  if (frame === shownFrame) return;
  shownFrame = frame;
  const row = loaded.data.subarray(frame * FRAME_SIZE, (frame + 1) * FRAME_SIZE);
  params.set(row.subarray(0, EXPR), OFFSET.expression);
  params.set(row.subarray(EXPR, EXPR + ROT), OFFSET.pose);
  cameraToView(OFFSET.pose + meta.root_joint * 3);
  // La translation capturée place la tête devant la caméra du téléphone ; ici
  // la tête reste au centre de la vue.
  params.fill(0, OFFSET.translation);
  if (!$('use-pose').checked) {
    for (const joint of HEAD_JOINTS) params.fill(0, OFFSET.pose + joint * 3, OFFSET.pose + joint * 3 + 3);
  }
  params.set($('use-identity').checked ? loaded.identity : loaded.savedIdentity, OFFSET.identity);
  $('scrub').value = frame;
  $('frame').textContent = `${frame + 1} / ${loaded.frames}`;
  syncSliders();
  evaluate();
}

async function loadCapture(capture) {
  const buffer = new Float32Array(await bytes(`/api/captures/${capture.id}/params`));
  loaded = {
    id: capture.id,
    fps: capture.fps,
    frames: capture.frames,
    identity: buffer.subarray(0, ID),
    data: buffer.subarray(ID),
    savedIdentity: params.slice(OFFSET.identity, OFFSET.identity + ID),
  };
  clip.src = `/api/captures/${capture.id}/video`;
  clip.hidden = false;
  $('player').hidden = false;
  $('scrub').max = capture.frames - 1;
  shownFrame = -1;
  showFrame(0);
  refreshCaptures();
}

function ejectCapture() {
  if (!loaded) return;
  clip.pause();
  clip.removeAttribute('src');
  clip.load();
  clip.hidden = true;
  $('player').hidden = true;
  // On rend le visage réglé avant la capture ; l'expression affichée reste,
  // pour pouvoir repartir d'une image de la capture.
  params.set(loaded.savedIdentity, OFFSET.identity);
  loaded = null;
  syncSliders();
  evaluate();
  refreshCaptures();
}

$('play').addEventListener('click', () => (clip.paused ? clip.play() : clip.pause()));
clip.addEventListener('play', () => { $('play').textContent = '❚❚'; });
clip.addEventListener('pause', () => { $('play').textContent = '▶'; });
clip.addEventListener('ended', () => {
  clip.currentTime = 0;
  showFrame(0);
});
$('scrub').addEventListener('input', () => {
  // Milieu de l'image visée, pour ne pas retomber sur la précédente.
  clip.currentTime = (Number($('scrub').value) + 0.5) / loaded.fps;
  showFrame(Number($('scrub').value));
});
for (const id of ['use-pose', 'use-identity']) {
  $(id).addEventListener('change', () => {
    const frame = shownFrame;
    shownFrame = -1;
    showFrame(frame);
  });
}
$('eject').addEventListener('click', ejectCapture);

function describeCapture(capture) {
  if (capture.stage === 'termine') {
    return `${capture.frames} images · ${(capture.frames / capture.fps).toFixed(1)} s`;
  }
  return STAGE_TEXT[capture.stage] ?? capture.stage;
}

let pollTimer = null;
async function refreshCaptures() {
  clearTimeout(pollTimer);
  const captures = await json('/api/captures');
  const list = $('capture-list');
  list.replaceChildren();
  if (!captures.length) {
    const empty = document.createElement('li');
    empty.className = 'hint';
    empty.textContent = 'Aucune capture pour l’instant.';
    list.append(empty);
  }
  for (const capture of captures) {
    const item = document.createElement('li');
    item.classList.toggle('active', loaded?.id === capture.id);
    const title = document.createElement('div');
    title.className = 'title';
    const name = document.createElement('span');
    name.className = 'name';
    name.textContent = capture.id;
    title.append(name);
    if (capture.stage === 'termine') {
      const open = document.createElement('button');
      open.type = 'button';
      open.textContent = loaded?.id === capture.id ? 'Ouverte' : 'Ouvrir';
      open.disabled = loaded?.id === capture.id;
      open.addEventListener('click', () => loadCapture(capture));
      title.append(open);
    }
    const state = document.createElement('div');
    state.className = 'state';
    state.classList.toggle('bad', capture.stage === 'erreur' || capture.stage === 'interrompue');
    state.textContent = describeCapture(capture);
    item.append(title, state);
    const detail = capture.message ?? capture.progress;
    if (detail) {
      const progress = document.createElement('div');
      progress.className = 'progress';
      progress.textContent = detail;
      item.append(progress);
    }
    list.append(item);
  }
  if (captures.some((capture) => RUNNING.has(capture.stage))) {
    pollTimer = setTimeout(refreshCaptures, POLL_MS);
  }
}
refreshCaptures();

function say(text, bad = false) {
  $('upload-message').className = bad ? 'hint bad' : 'hint';
  $('upload-message').textContent = text;
}

// Envoie une vidéo (fichier déposé ou enregistrement de la webcam) au pipeline.
async function sendCapture(file) {
  const submit = $('upload').querySelector('button[type="submit"]');
  const body = new FormData();
  body.append('video', file);
  body.append('name', $('upload-name').value);
  if ($('upload-seconds').value) body.append('max_seconds', $('upload-seconds').value);
  submit.disabled = true;
  $('camera-record').disabled = true;
  say('Envoi de la vidéo…');
  try {
    const response = await fetch('/api/captures', { method: 'POST', body });
    if (!response.ok) throw new Error((await response.json()).detail ?? response.statusText);
    say('Capture lancée.');
    $('upload').reset();
  } catch (error) {
    say(`Capture refusée : ${error.message}`, true);
  } finally {
    submit.disabled = false;
    $('camera-record').disabled = false;
    refreshCaptures();
  }
}

$('upload').addEventListener('submit', (event) => {
  event.preventDefault();
  sendCapture($('upload-file').files[0]);
});

// ------------------------------------------------------------------ webcam --

// Conteneurs acceptés par le serveur, par ordre de préférence : WebM pour
// Chrome et Firefox, MP4 pour Safari.
const RECORD_TYPES = [['video/webm', 'webm'], ['video/mp4', 'mp4']];
const RECORD_BITS_PER_SECOND = 8_000_000;
const CAMERA = { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } };

const cameraView = $('camera');
let cameraStream = null;
let recorder = null;
let recordTimer = null;

function closeCamera() {
  clearInterval(recordTimer);
  if (recorder) {
    // Fermeture pendant l'enregistrement : on jette ce qui a été filmé.
    recorder.onstop = null;
    if (recorder.state !== 'inactive') recorder.stop();
    recorder = null;
  }
  cameraStream?.getTracks().forEach((track) => track.stop());
  cameraStream = null;
  cameraView.srcObject = null;
  cameraView.hidden = true;
  $('camera-record').hidden = true;
  $('camera-record').textContent = 'Enregistrer';
  $('camera-time').hidden = true;
  $('camera-toggle').textContent = 'Ouvrir la webcam';
}

$('camera-toggle').addEventListener('click', async () => {
  if (cameraStream) {
    closeCamera();
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    // Le navigateur ne donne la caméra qu'aux pages locales ou en HTTPS.
    say('Webcam indisponible : ouvre la page par 127.0.0.1 ou localhost.', true);
    return;
  }
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({ video: CAMERA, audio: false });
  } catch (error) {
    say(`Webcam inaccessible : ${error.message}`, true);
    return;
  }
  cameraView.srcObject = cameraStream;
  cameraView.hidden = false;
  await cameraView.play();
  $('camera-record').hidden = false;
  $('camera-record').scrollIntoView({ block: 'nearest' });
  $('camera-toggle').textContent = 'Fermer la webcam';
  say('');
});

$('camera-record').addEventListener('click', async () => {
  if (recorder) {
    recorder.stop();
    return;
  }
  // Vérifié avant de filmer : le serveur refuserait l'envoi et la prise serait
  // perdue.
  if ((await json('/api/captures')).some((capture) => RUNNING.has(capture.stage))) {
    say('Une capture est déjà en cours : attends sa fin avant de filmer.', true);
    return;
  }
  const type = RECORD_TYPES.find(([mime]) => MediaRecorder.isTypeSupported(mime));
  if (!type) {
    say('Ce navigateur ne sait enregistrer ni en WebM ni en MP4.', true);
    return;
  }
  const [mimeType, extension] = type;
  const chunks = [];
  recorder = new MediaRecorder(cameraStream, { mimeType, videoBitsPerSecond: RECORD_BITS_PER_SECOND });
  recorder.ondataavailable = (event) => chunks.push(event.data);
  recorder.onstop = () => {
    const file = new File(chunks, `webcam.${extension}`, { type: mimeType });
    recorder = null;
    closeCamera();
    sendCapture(file);
  };
  recorder.start();
  const started = performance.now();
  const tick = () => {
    $('camera-time').textContent = `${Math.floor((performance.now() - started) / 1000)} s`;
  };
  tick();
  recordTimer = setInterval(tick, 250);
  $('camera-time').hidden = false;
  $('camera-record').textContent = 'Arrêter et lancer la capture';
  say('');
});

// ------------------------------------------------------------------ boucle --

renderer.setAnimationLoop(() => {
  if (loaded && !clip.paused) showFrame(Math.floor(clip.currentTime * loaded.fps));
  controls.update();
  renderer.render(scene, camera);
});
