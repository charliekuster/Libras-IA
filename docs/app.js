import {
  DrawingUtils,
  FilesetResolver,
  HandLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/vision_bundle.mjs";

const MEDIAPIPE_WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm";

const MODEL_URLS = {
  hand: "./modelos/hand_landmarker.task",
  letters: "./modelos/letras_knn.json",
  movements: "./modelos/movimentos_knn.json",
};

const FEATURE_SIZE = 63;
const MAX_DYNAMIC_HANDS = 2;
const DYNAMIC_FRAME_SIZE = FEATURE_SIZE * MAX_DYNAMIC_HANDS + MAX_DYNAMIC_HANDS;
const LETTER_STABLE_FRAMES = 6;
const GESTURE_STABLE_FRAMES = 8;
const LETTER_MIN_CONFIDENCE = 0.8;
const GESTURE_MIN_CONFIDENCE = 1.0;
const MIN_MOVEMENT_THRESHOLD = 0.018;

const elements = {
  video: document.getElementById("camera"),
  canvas: document.getElementById("overlay"),
  start: document.getElementById("startButton"),
  clear: document.getElementById("clearButton"),
  del: document.getElementById("deleteButton"),
  status: document.getElementById("status"),
  letter: document.getElementById("letter"),
  gesture: document.getElementById("gesture"),
  hands: document.getElementById("hands"),
  history: document.getElementById("history"),
};

const state = {
  running: false,
  ready: false,
  text: "",
  lastActionAt: 0,
  cooldownMs: 2000,
  dynamicBuffer: [],
  mirroredDynamicBuffer: [],
  letterCandidate: "",
  letterCandidateCount: 0,
  gestureCandidate: "",
  gestureCandidateCount: 0,
  movementThreshold: MIN_MOVEMENT_THRESHOLD,
  dynamicThreshold: GESTURE_MIN_CONFIDENCE,
  minDynamicPresence: 0.6,
};

let ctx;
let drawingUtils;
let handLandmarker;
let letterModel;
let movementModel;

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

  if (action === "gesture" && value) {
    const base = state.text.trimEnd();
    setHistory(`${base ? `${base} ` : ""}${value} `);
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
  state.gestureCandidate = "";
  state.gestureCandidateCount = 0;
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

function dynamicFrameFeatures(handLandmarksList) {
  const hands = [...(handLandmarksList || [])]
    .sort((a, b) => a[0].x - b[0].x)
    .slice(0, MAX_DYNAMIC_HANDS);
  const output = new Float32Array(DYNAMIC_FRAME_SIZE);
  const allXY = [];

  hands.forEach((hand, handIndex) => {
    for (const point of hand) {
      allXY.push([point.x, point.y]);
    }
    output[FEATURE_SIZE * MAX_DYNAMIC_HANDS + handIndex] = 1;
  });

  let centerX = 0;
  let centerY = 0;
  let scale = 1;
  if (allXY.length) {
    for (const point of allXY) {
      centerX += point[0];
      centerY += point[1];
    }
    centerX /= allXY.length;
    centerY /= allXY.length;

    scale = 0;
    for (const point of allXY) {
      scale = Math.max(scale, Math.hypot(point[0] - centerX, point[1] - centerY));
    }
    if (scale < 1e-6) scale = 1;
  }

  hands.forEach((hand, handIndex) => {
    let offset = handIndex * FEATURE_SIZE;
    for (const point of hand) {
      output[offset++] = (point.x - centerX) / scale;
      output[offset++] = (point.y - centerY) / scale;
      output[offset++] = (point.z || 0) / scale;
    }
  });

  return output;
}

function presenceRatio(frames) {
  if (!frames.length) return 0;
  let present = 0;
  for (const frame of frames) {
    const p1 = frame[FEATURE_SIZE * MAX_DYNAMIC_HANDS];
    const p2 = frame[FEATURE_SIZE * MAX_DYNAMIC_HANDS + 1];
    if (p1 + p2 > 0) present += 1;
  }
  return present / frames.length;
}

function motionScore(frames) {
  if (frames.length < 2) return 0;
  let total = 0;
  let count = 0;
  const coordLength = FEATURE_SIZE * MAX_DYNAMIC_HANDS;

  for (let frameIndex = 1; frameIndex < frames.length; frameIndex += 1) {
    const previous = frames[frameIndex - 1];
    const current = frames[frameIndex];
    const previousPresent = previous[coordLength] + previous[coordLength + 1] > 0;
    const currentPresent = current[coordLength] + current[coordLength + 1] > 0;
    if (!previousPresent || !currentPresent) continue;

    for (let index = 0; index < coordLength; index += 1) {
      total += Math.abs(current[index] - previous[index]);
      count += 1;
    }
  }

  return count ? total / count : 0;
}

function sequenceFeatureFromFrames(frames) {
  const sequenceLength = frames.length;
  const output = new Float32Array(sequenceLength * DYNAMIC_FRAME_SIZE * 2);

  for (let frameIndex = 0; frameIndex < sequenceLength; frameIndex += 1) {
    const frame = frames[frameIndex];
    const previous = frameIndex > 0 ? frames[frameIndex - 1] : null;
    const base = frameIndex * DYNAMIC_FRAME_SIZE * 2;

    for (let index = 0; index < DYNAMIC_FRAME_SIZE; index += 1) {
      output[base + index] = frame[index];
      output[base + DYNAMIC_FRAME_SIZE + index] = previous ? frame[index] - previous[index] : 0;
    }
  }

  return output;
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

function updateReadout(handCount, letterResult, gestureResult) {
  elements.hands.textContent = String(handCount);
  elements.letter.textContent = letterResult?.label || "-";
  elements.gesture.textContent = gestureResult?.label || "-";
}

function processRecognition(landmarks) {
  const handCount = landmarks.length;
  const mirroredLandmarks = mirrorLandmarksForModel(landmarks);
  let letterResult = null;
  let gestureResult = null;
  let movingEnough = false;

  state.dynamicBuffer.push(dynamicFrameFeatures(landmarks));
  state.mirroredDynamicBuffer.push(dynamicFrameFeatures(mirroredLandmarks));
  if (state.dynamicBuffer.length > movementModel.sequenceLength) {
    state.dynamicBuffer.shift();
  }
  if (state.mirroredDynamicBuffer.length > movementModel.sequenceLength) {
    state.mirroredDynamicBuffer.shift();
  }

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

  if (movementModel && state.dynamicBuffer.length === movementModel.sequenceLength) {
    const movement = Math.max(
      motionScore(state.dynamicBuffer),
      motionScore(state.mirroredDynamicBuffer),
    );
    const presence = Math.max(
      presenceRatio(state.dynamicBuffer),
      presenceRatio(state.mirroredDynamicBuffer),
    );
    movingEnough = movement >= state.movementThreshold && presence >= state.minDynamicPresence;

    if (movingEnough) {
      gestureResult = chooseBestPrediction(
        movementModel,
        [
          predictKnn(movementModel, sequenceFeatureFromFrames(state.dynamicBuffer), movementModel.k),
          predictKnn(
            movementModel,
            sequenceFeatureFromFrames(state.mirroredDynamicBuffer),
            movementModel.k,
          ),
        ],
        GESTURE_MIN_CONFIDENCE,
      );
    }
  }

  updateReadout(handCount, letterResult, gestureResult);

  const now = performance.now();
  if (now - state.lastActionAt < state.cooldownMs) return;

  if (gestureResult?.label && gestureResult.confidence >= state.dynamicThreshold && movingEnough) {
    const stableCount = trackCandidate("gesture", gestureResult.label);
    if (stableCount >= GESTURE_STABLE_FRAMES) {
      applyAction("gesture", gestureResult.label);
      state.dynamicBuffer = [];
      state.mirroredDynamicBuffer = [];
      clearCandidates();
      state.lastActionAt = now;
    }
    return;
  }

  if (handCount === 1 && letterResult?.label && !movingEnough) {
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

  if (handCount >= 2 && !movingEnough) {
    clearCandidates();
    applyAction("backspace");
    state.lastActionAt = now;
  }

  trackCandidate("letter", "");
  trackCandidate("gesture", "");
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

  const [letters, movements] = await Promise.all([
    loadJson(MODEL_URLS.letters),
    loadJson(MODEL_URLS.movements),
  ]);

  letterModel = prepareModel(letters);
  movementModel = prepareModel(movements);
  state.movementThreshold = Math.max(
    movementModel.movementThreshold || 0,
    MIN_MOVEMENT_THRESHOLD,
  );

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
  state.dynamicBuffer = [];
  state.mirroredDynamicBuffer = [];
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
