import {
  DrawingUtils,
  FilesetResolver,
  HandLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/vision_bundle.mjs";

const MEDIAPIPE_WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm";

const MODEL_URLS = {
  hand: "./modelos/hand_landmarker.task",
  letters: "./modelos/letras_knn.json",
};

const FEATURE_SIZE = 63;
const LETTER_STABLE_FRAMES = 6;
const LETTER_MIN_CONFIDENCE = 0.8;

const elements = {
  video: document.getElementById("camera"),
  canvas: document.getElementById("overlay"),
  start: document.getElementById("startButton"),
  clear: document.getElementById("clearButton"),
  del: document.getElementById("deleteButton"),
  status: document.getElementById("status"),
  letter: document.getElementById("letter"),
  hands: document.getElementById("hands"),
  history: document.getElementById("history"),
};

const state = {
  running: false,
  ready: false,
  text: "",
  lastActionAt: 0,
  cooldownMs: 2000,
  letterCandidate: "",
  letterCandidateCount: 0,
};

let ctx;
let drawingUtils;
let handLandmarker;
let letterModel;

function setStatus(value) {
  elements.status.textContent = value;
}

function setHistory(value) {
  state.text = value;
  elements.history.textContent = value || "_";
}

function applyAction(action, value = "") {
  if (action === "letter" && value) {
    setHistory(state.text + value);
    return true;
  }

  if (action === "space") {
    if (state.text.endsWith(" ")) return false;
    setHistory(`${state.text} `);
    return true;
  }

  if (action === "backspace") {
    setHistory(state.text.slice(0, -1));
    return true;
  }

  return false;
}

function clearCandidates() {
  state.letterCandidate = "";
  state.letterCandidateCount = 0;
}

function trackCandidate(kind, label) {
  const labelKey = `${kind}Candidate`;
  const countKey = `${kind}CandidateCount`;
  if (!label) {
    state[labelKey] = "";
    state[countKey] = 0;
    return 0;
  }

  if (state[labelKey] === label) {
    state[countKey] += 1;
  } else {
    state[labelKey] = label;
    state[countKey] = 1;
  }

  return state[countKey];
}

function normalizeLandmarks(landmarks) {
  const coords = landmarks.map((point) => [point.x, point.y, point.z || 0]);
  const wrist = coords[0];
  let scale = 0;

  for (const point of coords) {
    point[0] -= wrist[0];
    point[1] -= wrist[1];
    point[2] -= wrist[2];
    scale = Math.max(scale, Math.hypot(point[0], point[1]));
  }

  if (scale < 1e-6) scale = 1;

  const features = new Float32Array(FEATURE_SIZE);
  let offset = 0;
  for (const point of coords) {
    features[offset++] = point[0] / scale;
    features[offset++] = point[1] / scale;
    features[offset++] = point[2] / scale;
  }

  return features;
}

function mirrorLandmarksForModel(handLandmarksList) {
  return (handLandmarksList || []).map((hand) =>
    hand.map((point) => ({
      ...point,
      x: 1 - point.x,
    })),
  );
}

function prepareModel(model) {
  const prepared = { ...model };
  if (model.samplesBase64 && model.responsesBase64) {
    prepared.samples = decodeFloat32(model.samplesBase64);
    prepared.responses = decodeInt16(model.responsesBase64);
    delete prepared.samplesBase64;
    delete prepared.responsesBase64;
    return prepared;
  }

  prepared.samples = Float32Array.from(model.samples);
  prepared.responses = Int16Array.from(model.responses);
  return prepared;
}

function decodeBytes(base64) {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }
  return bytes;
}

function decodeFloat32(base64) {
  const bytes = decodeBytes(base64);
  return new Float32Array(bytes.buffer);
}

function decodeInt16(base64) {
  const bytes = decodeBytes(base64);
  return new Int16Array(bytes.buffer);
}

async function loadJson(url) {
  const response = await fetch(url, { cache: "force-cache" });
  if (!response.ok) throw new Error(`Falha ao carregar ${url}`);
  return response.json();
}

function predictKnn(model, features, kOverride) {
  const k = kOverride || model.k || 5;
  const bestDistances = Array(k).fill(Number.POSITIVE_INFINITY);
  const bestResponses = Array(k).fill(-1);
  let worstIndex = 0;

  for (let row = 0; row < model.rows; row += 1) {
    const sampleOffset = row * model.cols;
    let distance = 0;

    for (let col = 0; col < model.cols; col += 1) {
      const diff = features[col] - model.samples[sampleOffset + col];
      distance += diff * diff;
      if (distance > bestDistances[worstIndex]) break;
    }

    if (distance < bestDistances[worstIndex]) {
      bestDistances[worstIndex] = distance;
      bestResponses[worstIndex] = model.responses[row];

      worstIndex = 0;
      for (let index = 1; index < k; index += 1) {
        if (bestDistances[index] > bestDistances[worstIndex]) worstIndex = index;
      }
    }
  }

  const votes = new Map();
  const distanceSums = new Map();
  for (let index = 0; index < k; index += 1) {
    const response = bestResponses[index];
    if (response < 0) continue;
    votes.set(response, (votes.get(response) || 0) + 1);
    distanceSums.set(response, (distanceSums.get(response) || 0) + bestDistances[index]);
  }

  let winner = -1;
  let winnerVotes = -1;
  let winnerDistance = Number.POSITIVE_INFINITY;
  for (const [response, voteCount] of votes.entries()) {
    const avgDistance = distanceSums.get(response) / voteCount;
    if (voteCount > winnerVotes || (voteCount === winnerVotes && avgDistance < winnerDistance)) {
      winner = response;
      winnerVotes = voteCount;
      winnerDistance = avgDistance;
    }
  }

  return {
    label: model.labels[winner] || "",
    confidence: winnerVotes > 0 ? winnerVotes / k : 0,
    distance: winnerDistance,
  };
}

function isReliablePrediction(model, result, minConfidence) {
  if (!result?.label || result.confidence < minConfidence) return false;
  const threshold = model.distanceThresholds?.[result.label];
  if (threshold && result.distance > threshold) return false;
  return true;
}

function chooseBestPrediction(model, results, minConfidence) {
  const reliable = results.filter((result) => isReliablePrediction(model, result, minConfidence));
  if (!reliable.length) return null;
  reliable.sort((a, b) => {
    if (b.confidence !== a.confidence) return b.confidence - a.confidence;
    return a.distance - b.distance;
  });
  return reliable[0];
}

function resizeCanvas() {
  const width = elements.video.videoWidth || elements.video.clientWidth;
  const height = elements.video.videoHeight || elements.video.clientHeight;
  if (!width || !height) return;

  if (elements.canvas.width !== width || elements.canvas.height !== height) {
    elements.canvas.width = width;
    elements.canvas.height = height;
  }
}

function drawHands(landmarks) {
  ctx.clearRect(0, 0, elements.canvas.width, elements.canvas.height);
  for (const hand of landmarks) {
    drawingUtils.drawConnectors(hand, HandLandmarker.HAND_CONNECTIONS, {
      color: "#5ee0a0",
      lineWidth: 4,
    });
    drawingUtils.drawLandmarks(hand, {
      color: "#f4f7f8",
      lineWidth: 2,
      radius: 4,
    });
  }
}

function updateReadout(handCount, letterResult) {
  elements.hands.textContent = String(handCount);
  elements.letter.textContent = letterResult?.label || "-";
}

function processRecognition(landmarks) {
  const handCount = landmarks.length;
  const mirroredLandmarks = mirrorLandmarksForModel(landmarks);
  let letterResult = null;

  if (handCount === 1) {
    letterResult = chooseBestPrediction(
      letterModel,
      [
        predictKnn(letterModel, normalizeLandmarks(landmarks[0]), letterModel.k),
        predictKnn(letterModel, normalizeLandmarks(mirroredLandmarks[0]), letterModel.k),
      ],
      LETTER_MIN_CONFIDENCE,
    );
  }

  updateReadout(handCount, letterResult);

  const now = performance.now();
  if (now - state.lastActionAt < state.cooldownMs) return;

  if (handCount === 1 && letterResult?.label) {
    const stableCount = trackCandidate("letter", letterResult.label);
    if (stableCount >= LETTER_STABLE_FRAMES) {
      applyAction("letter", letterResult.label);
      clearCandidates();
      state.lastActionAt = now;
    }
    return;
  }

  if (handCount === 0) {
    clearCandidates();
    if (applyAction("space")) state.lastActionAt = now;
    return;
  }

  if (handCount >= 2) {
    clearCandidates();
    applyAction("backspace");
    state.lastActionAt = now;
  }

  trackCandidate("letter", "");
}

async function loop() {
  if (!state.running) return;

  resizeCanvas();
  if (elements.video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
    const results = handLandmarker.detectForVideo(elements.video, performance.now());
    const landmarks = results.landmarks || [];
    drawHands(landmarks);
    processRecognition(landmarks);
  }

  requestAnimationFrame(loop);
}

async function loadEverything() {
  setStatus("Carregando");
  elements.start.disabled = true;

  const vision = await FilesetResolver.forVisionTasks(
    MEDIAPIPE_WASM_URL,
  );

  const letters = await loadJson(MODEL_URLS.letters);
  letterModel = prepareModel(letters);

  handLandmarker = await createHandLandmarker(vision);

  ctx = elements.canvas.getContext("2d");
  drawingUtils = new DrawingUtils(ctx);
  state.ready = true;
  elements.start.disabled = false;
  setStatus("Pronto");
}

async function createHandLandmarker(vision) {
  const commonOptions = {
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.7,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.7,
  };

  try {
    return await HandLandmarker.createFromOptions(vision, {
      ...commonOptions,
      baseOptions: {
        modelAssetPath: MODEL_URLS.hand,
        delegate: "GPU",
      },
    });
  } catch (error) {
    console.warn("GPU indisponivel, tentando CPU.", error);
    return HandLandmarker.createFromOptions(vision, {
      ...commonOptions,
      baseOptions: {
        modelAssetPath: MODEL_URLS.hand,
        delegate: "CPU",
      },
    });
  }
}

async function startCamera() {
  if (!state.ready || state.running) return;

  setStatus("Abrindo camera");
  const stream = await navigator.mediaDevices.getUserMedia({
    video: {
      facingMode: "user",
      width: { ideal: 1280 },
      height: { ideal: 720 },
    },
    audio: false,
  });

  elements.video.srcObject = stream;
  await elements.video.play();
  state.running = true;
  elements.start.textContent = "Rodando";
  elements.start.disabled = true;
  setStatus("Ao vivo");
  requestAnimationFrame(loop);
}

elements.start.addEventListener("click", async () => {
  try {
    await startCamera();
  } catch (error) {
    console.error(error);
    setStatus("Camera bloqueada");
    elements.start.disabled = false;
  }
});

elements.clear.addEventListener("click", () => {
  setHistory("");
  clearCandidates();
  state.lastActionAt = performance.now();
});

elements.del.addEventListener("click", () => {
  applyAction("backspace");
  clearCandidates();
  state.lastActionAt = performance.now();
});

loadEverything().catch((error) => {
  console.error(error);
  setStatus("Falha ao carregar");
  elements.start.disabled = true;
});
