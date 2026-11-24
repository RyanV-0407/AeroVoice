/**
 * AeroVoice KWS • Client-Side Neural Inference Runtime
 * Model: BC-ResNet-3 with Conv1D Mel-Spectrogram Front-End
 */

const LABELS = [
  "yes", "no", "up", "down", "left", "right",
  "on", "off", "stop", "go", "unknown", "silence"
];

const TARGET_SET = new Set(["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]);

// Elements
const statusDot = document.getElementById("statusDot");
const statusLabel = document.getElementById("statusLabel");
const waveformCanvas = document.getElementById("waveformCanvas");
const canvasCtx = waveformCanvas.getContext("2d");
const waveformStatus = document.getElementById("waveformStatus");
const recordBtn = document.getElementById("recordBtn");
const recordBtnText = document.getElementById("recordBtnText");
const streamToggleBtn = document.getElementById("streamToggleBtn");
const streamBtnText = document.getElementById("streamBtnText");
const latencyBadge = document.getElementById("latencyBadge");
const topClassWord = document.getElementById("topClassWord");
const topClassConf = document.getElementById("topClassConf");
const probList = document.getElementById("probList");
const sampleGrid = document.getElementById("sampleGrid");

let ortSession = null;
let audioContext = null;
let mediaStream = null;
let isRecording = false;
let isStreaming = false;
let streamInterval = null;
let ringBuffer = new Float32Array(16000);
let ringBufferIndex = 0;
let analyserNode = null;

// Populate probability meters
function initMeters() {
  probList.innerHTML = "";
  LABELS.forEach((label) => {
    const isTarget = TARGET_SET.has(label);
    const item = document.createElement("div");
    item.className = "prob-item";
    item.innerHTML = `
      <span class="prob-name ${isTarget ? 'target' : ''}">${label}</span>
      <div class="prob-meter">
        <div class="prob-fill" id="meter-${label}"></div>
      </div>
      <span class="prob-val" id="val-${label}">0%</span>
    `;
    probList.appendChild(item);
  });
}

// Load ONNX Model
async function initEngine() {
  try {
    statusLabel.textContent = "Loading WASM...";
    ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 2);
    ort.env.wasm.simd = true;

    ortSession = await ort.InferenceSession.create("model/kws_e2e.onnx", {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all"
    });

    statusDot.className = "status-indicator ready";
    statusLabel.textContent = "Engine Ready";
    waveformStatus.textContent = "Idle • Ready to record";
  } catch (err) {
    console.error("ONNX Load Error:", err);
    statusLabel.textContent = "Error loading model";
    waveformStatus.textContent = "Model failed to load";
  }
}

// Draw Oscilloscope
function renderWaveform() {
  if (!analyserNode) {
    canvasCtx.fillStyle = "#090a0f";
    canvasCtx.fillRect(0, 0, waveformCanvas.width, waveformCanvas.height);
    canvasCtx.strokeStyle = "#222634";
    canvasCtx.lineWidth = 1.5;
    canvasCtx.beginPath();
    canvasCtx.moveTo(0, waveformCanvas.height / 2);
    canvasCtx.lineTo(waveformCanvas.width, waveformCanvas.height / 2);
    canvasCtx.stroke();
    return;
  }

  const bufferLength = analyserNode.fftSize;
  const dataArray = new Uint8Array(bufferLength);
  analyserNode.getByteTimeDomainData(dataArray);

  canvasCtx.fillStyle = "#090a0f";
  canvasCtx.fillRect(0, 0, waveformCanvas.width, waveformCanvas.height);

  canvasCtx.lineWidth = 1.5;
  canvasCtx.strokeStyle = isRecording ? "#ef4444" : "#60a5fa";
  canvasCtx.beginPath();

  const sliceWidth = (waveformCanvas.width * 1.0) / bufferLength;
  let x = 0;

  for (let i = 0; i < bufferLength; i++) {
    const v = dataArray[i] / 128.0;
    const y = (v * waveformCanvas.height) / 2;

    if (i === 0) canvasCtx.moveTo(x, y);
    else canvasCtx.lineTo(x, y);

    x += sliceWidth;
  }

  canvasCtx.lineTo(waveformCanvas.width, waveformCanvas.height / 2);
  canvasCtx.stroke();

  requestAnimationFrame(renderWaveform);
}

// Setup Mic
async function initMic() {
  if (audioContext && mediaStream) return true;
  try {
    audioContext = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
    mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: true }
    });

    const source = audioContext.createMediaStreamSource(mediaStream);
    analyserNode = audioContext.createAnalyser();
    analyserNode.fftSize = 1024;
    source.connect(analyserNode);

    renderWaveform();
    return true;
  } catch (err) {
    console.error("Mic access denied:", err);
    alert("Microphone permission required for live testing.");
    return false;
  }
}

// Run Inference
async function classifyAudio(pcm) {
  if (!ortSession) return;
  const t0 = performance.now();

  try {
    let inputTensor;
    if (pcm.length === 16000) {
      inputTensor = new ort.Tensor("float32", pcm, [1, 16000]);
    } else {
      const padded = new Float32Array(16000);
      padded.set(pcm.slice(0, 16000));
      inputTensor = new ort.Tensor("float32", padded, [1, 16000]);
    }

    const res = await ortSession.run({ audio: inputTensor });
    const probs = Array.from(res.probabilities.data);
    const latency = (performance.now() - t0).toFixed(1);

    latencyBadge.textContent = `${latency} ms`;

    // Find max
    let maxIdx = 0;
    let maxVal = probs[0];
    for (let i = 1; i < probs.length; i++) {
      if (probs[i] > maxVal) {
        maxVal = probs[i];
        maxIdx = i;
      }
    }

    const topWord = LABELS[maxIdx];
    const topPct = (maxVal * 100).toFixed(1);

    topClassWord.textContent = topWord;
    topClassConf.textContent = `${topPct}% Confidence`;
    if (maxVal > 0.45 && TARGET_SET.has(topWord)) {
      topClassConf.className = "spotlight-confidence high";
    } else {
      topClassConf.className = "spotlight-confidence";
    }

    // Update bars
    LABELS.forEach((lbl, idx) => {
      const val = probs[idx];
      const pct = (val * 100).toFixed(0);
      const meter = document.getElementById(`meter-${lbl}`);
      const valEl = document.getElementById(`val-${lbl}`);
      if (meter && valEl) {
        meter.style.width = `${Math.min(100, Math.max(2, val * 100))}%`;
        valEl.textContent = `${pct}%`;
        meter.className = idx === maxIdx ? "prob-fill winner" : "prob-fill";
      }
    });

  } catch (err) {
    console.error("Inference Error:", err);
  }
}

// Push to Talk (1.2s)
recordBtn.addEventListener("click", async () => {
  if (isRecording || isStreaming) return;
  const ok = await initMic();
  if (!ok) return;

  if (audioContext.state === "suspended") await audioContext.resume();

  isRecording = true;
  recordBtn.classList.add("recording");
  recordBtnText.textContent = "Listening... Speak now";
  waveformStatus.textContent = "🔴 Recording 1.2s";

  const bufferSize = 4096;
  const scriptNode = audioContext.createScriptProcessor(bufferSize, 1, 1);
  const recorded = [];

  scriptNode.onaudioprocess = (e) => {
    if (!isRecording) return;
    recorded.push(new Float32Array(e.inputBuffer.getChannelData(0)));
  };

  const source = audioContext.createMediaStreamSource(mediaStream);
  source.connect(scriptNode);
  scriptNode.connect(audioContext.destination);

  setTimeout(async () => {
    isRecording = false;
    source.disconnect(scriptNode);
    scriptNode.disconnect();

    recordBtn.classList.remove("recording");
    recordBtnText.textContent = "Record 1.2s Keyword";
    waveformStatus.textContent = "Processing audio...";

    const totalLen = recorded.reduce((acc, c) => acc + c.length, 0);
    const fullAudio = new Float32Array(totalLen);
    let offset = 0;
    for (const chunk of recorded) {
      fullAudio.set(chunk, offset);
      offset += chunk.length;
    }

    // Resample to 16000
    const ratio = audioContext.sampleRate / 16000;
    const target16k = new Float32Array(16000);
    for (let i = 0; i < 16000; i++) {
      const srcIdx = Math.floor(i * ratio);
      target16k[i] = srcIdx < fullAudio.length ? fullAudio[srcIdx] : 0;
    }

    // Auto-gain
    let maxVal = 0;
    for (let i = 0; i < target16k.length; i++) {
      if (Math.abs(target16k[i]) > maxVal) maxVal = Math.abs(target16k[i]);
    }
    if (maxVal > 0.001) {
      const scale = 0.85 / maxVal;
      for (let i = 0; i < target16k.length; i++) target16k[i] *= scale;
    }

    await classifyAudio(target16k);
    waveformStatus.textContent = "Idle • Ready to record";
  }, 1200);
});

// Continuous Stream
streamToggleBtn.addEventListener("click", async () => {
  if (isRecording) return;

  if (isStreaming) {
    isStreaming = false;
    clearInterval(streamInterval);
    streamToggleBtn.classList.remove("active");
    streamBtnText.textContent = "Continuous Stream Mode";
    waveformStatus.textContent = "Idle • Ready to record";
    return;
  }

  const ok = await initMic();
  if (!ok) return;

  if (audioContext.state === "suspended") await audioContext.resume();

  isStreaming = true;
  streamToggleBtn.classList.add("active");
  streamBtnText.textContent = "Stop Continuous Stream";
  waveformStatus.textContent = "🟢 Streaming (50ms hop)";

  const scriptNode = audioContext.createScriptProcessor(2048, 1, 1);
  const source = audioContext.createMediaStreamSource(mediaStream);

  scriptNode.onaudioprocess = (e) => {
    if (!isStreaming) return;
    const input = e.inputBuffer.getChannelData(0);
    for (let i = 0; i < input.length; i++) {
      ringBuffer[ringBufferIndex] = input[i];
      ringBufferIndex = (ringBufferIndex + 1) % 16000;
    }
  };

  source.connect(scriptNode);
  scriptNode.connect(audioContext.destination);

  streamInterval = setInterval(() => {
    if (!isStreaming) return;
    const ordered = new Float32Array(16000);
    const tail = 16000 - ringBufferIndex;
    ordered.set(ringBuffer.subarray(ringBufferIndex, 16000), 0);
    ordered.set(ringBuffer.subarray(0, ringBufferIndex), tail);

    classifyAudio(ordered);
  }, 250);
});

// Sample Buttons
sampleGrid.addEventListener("click", async (e) => {
  const chip = e.target.closest(".sample-chip");
  if (!chip || isRecording) return;

  const word = chip.dataset.word;
  waveformStatus.textContent = `Testing sample: ${word}...`;

  try {
    const res = await fetch(`samples/${word}.wav`);
    const buf = await res.arrayBuffer();
    const tempCtx = new (window.AudioContext || window.webkitAudioContext)();
    const decoded = await tempCtx.decodeAudioData(buf);
    const channel = decoded.getChannelData(0);

    const target16k = new Float32Array(16000);
    const step = channel.length / 16000;
    for (let i = 0; i < 16000; i++) {
      const idx = Math.floor(i * step);
      target16k[i] = idx < channel.length ? channel[idx] : 0;
    }

    // Static waveform draw
    canvasCtx.fillStyle = "#090a0f";
    canvasCtx.fillRect(0, 0, waveformCanvas.width, waveformCanvas.height);
    canvasCtx.strokeStyle = "#60a5fa";
    canvasCtx.lineWidth = 1.5;
    canvasCtx.beginPath();
    const sliceWidth = waveformCanvas.width / 16000;
    for (let i = 0; i < 16000; i += 20) {
      const x = i * sliceWidth;
      const y = (1 + target16k[i]) * (waveformCanvas.height / 2);
      if (i === 0) canvasCtx.moveTo(x, y);
      else canvasCtx.lineTo(x, y);
    }
    canvasCtx.stroke();

    await classifyAudio(target16k);
    waveformStatus.textContent = `Completed sample: ${word}`;
  } catch (err) {
    console.error("Sample error:", err);
    waveformStatus.textContent = "Sample test failed";
  }
});

// Init
window.addEventListener("DOMContentLoaded", () => {
  initMeters();
  renderWaveform();
  initEngine();
});
