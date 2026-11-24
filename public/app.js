/**
 * AeroVoice KWS • Client-Side Neural Inference & Real-Time Audio DSP
 * Model: BC-ResNet-3 ONNX with Conv1D Mel-Spectrogram Front-End
 */

const LABELS = [
  "yes", "no", "up", "down", "left", "right",
  "on", "off", "stop", "go", "unknown", "silence"
];

const TARGET_SET = new Set(["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]);

// DOM Elements
const modelStatusPill = document.getElementById("modelStatusPill");
const modelStatusText = document.getElementById("modelStatusText");
const statusDot = modelStatusPill.querySelector(".status-dot");
const recordBtn = document.getElementById("recordBtn");
const recordBtnText = document.getElementById("recordBtnText");
const streamToggleBtn = document.getElementById("streamToggleBtn");
const streamBtnText = document.getElementById("streamBtnText");
const liveIndicator = document.getElementById("liveIndicator");
const overlayStatus = document.getElementById("overlayStatus");
const latencyDisplay = document.getElementById("latencyDisplay");
const confidenceBadge = document.getElementById("confidenceBadge");
const topWordLabel = document.getElementById("topWordLabel");
const topWordBar = document.getElementById("topWordBar");
const predMeta = document.getElementById("predMeta");
const probList = document.getElementById("probList");
const sampleButtons = document.getElementById("sampleButtons");
const waveformCanvas = document.getElementById("waveformCanvas");
const canvasCtx = waveformCanvas.getContext("2d");

// Application State
let ortSession = null;
let audioContext = null;
let mediaStream = null;
let isRecording = false;
let isStreaming = false;
let streamInterval = null;
let ringBuffer = new Float32Array(16000); // 1.0 second rolling buffer
let ringBufferIndex = 0;
let visualizerAnimation = null;
let analyserNode = null;

// Initialize 12-Class Probability Bars in UI
function initProbRows() {
  probList.innerHTML = "";
  LABELS.forEach((label) => {
    const isTarget = TARGET_SET.has(label);
    const row = document.createElement("div");
    row.className = "prob-row";
    row.id = `row-${label}`;
    row.innerHTML = `
      <span class="prob-name ${isTarget ? 'target' : ''}">${label}</span>
      <div class="prob-track">
        <div class="prob-fill" id="bar-${label}" style="width: 0%"></div>
      </div>
      <span class="prob-pct" id="pct-${label}">0.0%</span>
    `;
    probList.appendChild(row);
  });
}

// Load ONNX Model into WebAssembly/SIMD Runtime
async function initONNX() {
  try {
    statusDot.className = "status-dot working";
    modelStatusText.textContent = "Loading ONNX Engine...";
    
    // Configure ONNX Runtime Web
    ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 2);
    ort.env.wasm.simd = true;

    // Load end-to-end model (includes Conv1D STFT + Mel Filterbanks + BC-ResNet-3)
    ortSession = await ort.InferenceSession.create("model/kws_e2e.onnx", {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all"
    });

    statusDot.className = "status-dot ready";
    modelStatusText.textContent = "Engine Ready (WASM SIMD)";
    document.getElementById("engineRuntimeChip").textContent = "ONNX Web • 140 KB INT8";
    overlayStatus.textContent = "Ready • Press Record or Test Samples";
    console.log("✅ ONNX Model successfully loaded into browser runtime!");
  } catch (err) {
    console.error("Failed to load ONNX model:", err);
    statusDot.className = "status-dot";
    modelStatusText.textContent = "Load Error (Check Console)";
    overlayStatus.textContent = "Engine Load Failed";
  }
}

// Run Inference on a 1.0-second 16 kHz Float32Array
async function runInference(audioData) {
  if (!ortSession) return;

  const t0 = performance.now();
  try {
    // Ensure shape is exactly [1, 16000]
    let inputTensor;
    if (audioData.length === 16000) {
      inputTensor = new ort.Tensor("float32", audioData, [1, 16000]);
    } else {
      const padded = new Float32Array(16000);
      padded.set(audioData.slice(0, 16000));
      inputTensor = new ort.Tensor("float32", padded, [1, 16000]);
    }

    const feeds = { audio: inputTensor };
    const results = await ortSession.run(feeds);
    const outputTensor = results.probabilities;
    const probs = Array.from(outputTensor.data);
    const latency = (performance.now() - t0).toFixed(1);

    updateResults(probs, latency);
  } catch (err) {
    console.error("Inference execution error:", err);
  }
}

// Update UI with Prediction Confidences
function updateResults(probs, latency) {
  latencyDisplay.textContent = `${latency} ms`;

  // Find top prediction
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

  // Update Hero Result
  topWordLabel.textContent = topWord;
  topWordBar.style.width = `${topPct}%`;
  confidenceBadge.textContent = `${topPct}% Confidence`;

  if (TARGET_SET.has(topWord) && maxVal > 0.45) {
    topWordLabel.style.color = "#38bdf8";
    confidenceBadge.style.color = "#38bdf8";
    confidenceBadge.style.borderColor = "rgba(56, 189, 248, 0.4)";
    predMeta.textContent = `🎯 Valid Target Keyword Detected (${latency} ms on-device)`;
  } else if (topWord === "silence") {
    topWordLabel.style.color = "#64748b";
    confidenceBadge.style.color = "#64748b";
    predMeta.textContent = "Ambient background / silence detected.";
  } else {
    topWordLabel.style.color = "#f59e0b";
    confidenceBadge.style.color = "#f59e0b";
    predMeta.textContent = "Unclassified or out-of-vocabulary sound.";
  }

  // Update individual class bars
  LABELS.forEach((label, idx) => {
    const val = probs[idx];
    const pct = (val * 100).toFixed(1);
    const bar = document.getElementById(`bar-${label}`);
    const pctEl = document.getElementById(`pct-${label}`);

    if (bar && pctEl) {
      bar.style.width = `${Math.min(100, Math.max(2, val * 100))}%`;
      pctEl.textContent = `${pct}%`;

      if (idx === maxIdx) {
        bar.className = "prob-fill winner";
      } else if (val > 0.05) {
        bar.className = "prob-fill active";
      } else {
        bar.className = "prob-fill";
      }
    }
  });
}

// Continuous Canvas Waveform Visualizer
function drawWaveform() {
  if (!analyserNode) {
    // Draw idle resting line
    canvasCtx.fillStyle = "#090d15";
    canvasCtx.fillRect(0, 0, waveformCanvas.width, waveformCanvas.height);
    canvasCtx.strokeStyle = "rgba(56, 189, 248, 0.25)";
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

  canvasCtx.fillStyle = "#090d15";
  canvasCtx.fillRect(0, 0, waveformCanvas.width, waveformCanvas.height);

  canvasCtx.lineWidth = 2;
  canvasCtx.strokeStyle = isRecording ? "#f43f5e" : "#38bdf8";
  canvasCtx.beginPath();

  const sliceWidth = (waveformCanvas.width * 1.0) / bufferLength;
  let x = 0;

  for (let i = 0; i < bufferLength; i++) {
    const v = dataArray[i] / 128.0;
    const y = (v * waveformCanvas.height) / 2;

    if (i === 0) {
      canvasCtx.moveTo(x, y);
    } else {
      canvasCtx.lineTo(x, y);
    }
    x += sliceWidth;
  }

  canvasCtx.lineTo(waveformCanvas.width, waveformCanvas.height / 2);
  canvasCtx.stroke();

  visualizerAnimation = requestAnimationFrame(drawWaveform);
}

// Setup Microphone Audio Stream
async function setupAudio() {
  if (audioContext && mediaStream) return true;

  try {
    audioContext = new (window.AudioContext || window.webkitAudioContext)({
      sampleRate: 16000
    });
    mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: true
      }
    });

    const source = audioContext.createMediaStreamSource(mediaStream);
    analyserNode = audioContext.createAnalyser();
    analyserNode.fftSize = 1024;
    source.connect(analyserNode);

    drawWaveform();
    return true;
  } catch (err) {
    console.error("Microphone access denied or error:", err);
    alert("Microphone permission was denied. Please allow microphone access in your browser settings to test live voice!");
    return false;
  }
}

// 1.2-Second Push-To-Talk Recording
recordBtn.addEventListener("click", async () => {
  if (isRecording || isStreaming) return;

  const ok = await setupAudio();
  if (!ok) return;

  if (audioContext.state === "suspended") {
    await audioContext.resume();
  }

  isRecording = true;
  recordBtn.classList.add("recording");
  recordBtnText.textContent = "Listening... Speak Now!";
  liveIndicator.className = "deck-indicator recording";
  overlayStatus.textContent = "🔴 RECORDING (1.2s)";

  // Use ScriptProcessor for straightforward capture
  const bufferSize = 4096;
  const scriptNode = audioContext.createScriptProcessor(bufferSize, 1, 1);
  const recordedSamples = [];

  scriptNode.onaudioprocess = (e) => {
    if (!isRecording) return;
    const input = e.inputBuffer.getChannelData(0);
    recordedSamples.push(new Float32Array(input));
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
    liveIndicator.className = "deck-indicator";
    overlayStatus.textContent = "Analyzing Audio...";

    // Flatten recorded chunks
    const totalLength = recordedSamples.reduce((acc, curr) => acc + curr.length, 0);
    const fullAudio = new Float32Array(totalLength);
    let offset = 0;
    for (const chunk of recordedSamples) {
      fullAudio.set(chunk, offset);
      offset += chunk.length;
    }

    // Resample / trim to exactly 16000 samples
    let sampleRateRatio = audioContext.sampleRate / 16000;
    let target16k;

    if (Math.abs(audioContext.sampleRate - 16000) < 50) {
      target16k = fullAudio.slice(0, 16000);
    } else {
      // Linear interpolation resampler
      const outLength = Math.floor(fullAudio.length / sampleRateRatio);
      target16k = new Float32Array(Math.min(16000, outLength));
      for (let i = 0; i < target16k.length; i++) {
        const srcIdx = i * sampleRateRatio;
        const low = Math.floor(srcIdx);
        const high = Math.min(fullAudio.length - 1, low + 1);
        const frac = srcIdx - low;
        target16k[i] = fullAudio[low] * (1 - frac) + fullAudio[high] * frac;
      }
    }

    // Auto-gain normalize
    let maxAbs = 0;
    for (let i = 0; i < target16k.length; i++) {
      if (Math.abs(target16k[i]) > maxAbs) maxAbs = Math.abs(target16k[i]);
    }
    if (maxAbs > 0.001) {
      const scale = 0.85 / maxAbs;
      for (let i = 0; i < target16k.length; i++) {
        target16k[i] *= scale;
      }
    }

    await runInference(target16k);
    overlayStatus.textContent = "Ready • Press Record or Test Samples";
  }, 1200);
});

// Continuous Streaming Mode Toggle
streamToggleBtn.addEventListener("click", async () => {
  if (isRecording) return;

  if (isStreaming) {
    // Stop Streaming
    isStreaming = false;
    clearInterval(streamInterval);
    streamToggleBtn.classList.remove("active");
    streamBtnText.textContent = "Continuous Stream Mode";
    liveIndicator.className = "deck-indicator";
    overlayStatus.textContent = "Ready • Press Record or Test Samples";
    return;
  }

  const ok = await setupAudio();
  if (!ok) return;

  if (audioContext.state === "suspended") {
    await audioContext.resume();
  }

  isStreaming = true;
  streamToggleBtn.classList.add("active");
  streamBtnText.textContent = "Stop Continuous Stream";
  liveIndicator.className = "deck-indicator streaming";
  overlayStatus.textContent = "🟢 CONTINUOUS LISTENING";

  const bufferSize = 2048;
  const scriptNode = audioContext.createScriptProcessor(bufferSize, 1, 1);
  const source = audioContext.createMediaStreamSource(mediaStream);

  scriptNode.onaudioprocess = (e) => {
    if (!isStreaming) return;
    const input = e.inputBuffer.getChannelData(0);
    // Push into ring buffer
    for (let i = 0; i < input.length; i++) {
      ringBuffer[ringBufferIndex] = input[i];
      ringBufferIndex = (ringBufferIndex + 1) % 16000;
    }
  };

  source.connect(scriptNode);
  scriptNode.connect(audioContext.destination);

  // Poll inference every 250ms (sliding window)
  streamInterval = setInterval(() => {
    if (!isStreaming) return;
    // Unroll ring buffer in chronological order
    const ordered = new Float32Array(16000);
    const tail = 16000 - ringBufferIndex;
    ordered.set(ringBuffer.subarray(ringBufferIndex, 16000), 0);
    ordered.set(ringBuffer.subarray(0, ringBufferIndex), tail);

    runInference(ordered);
  }, 250);
});

// Handle Pre-Recorded Sample Test Buttons
sampleButtons.addEventListener("click", async (e) => {
  const btn = e.target.closest(".btn-sample");
  if (!btn || isRecording) return;

  const word = btn.dataset.word;
  overlayStatus.textContent = `Testing Sample: "${word}"...`;

  try {
    const resp = await fetch(`samples/${word}.wav`);
    if (!resp.ok) throw new Error("Sample file not found");
    const arrayBuf = await resp.arrayBuffer();

    const tempAudioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const audioBuf = await tempAudioCtx.decodeAudioData(arrayBuf);
    const channelData = audioBuf.getChannelData(0);

    // Resample / scale to 16000 samples
    const resampled = new Float32Array(16000);
    const step = channelData.length / 16000;
    for (let i = 0; i < 16000; i++) {
      const idx = Math.floor(i * step);
      resampled[i] = idx < channelData.length ? channelData[idx] : 0;
    }

    // Draw static waveform for sample
    canvasCtx.fillStyle = "#090d15";
    canvasCtx.fillRect(0, 0, waveformCanvas.width, waveformCanvas.height);
    canvasCtx.lineWidth = 2;
    canvasCtx.strokeStyle = "#2dd4bf";
    canvasCtx.beginPath();
    const sliceWidth = waveformCanvas.width / 16000;
    for (let i = 0; i < 16000; i += 20) {
      const x = i * sliceWidth;
      const y = (1 + resampled[i]) * (waveformCanvas.height / 2);
      if (i === 0) canvasCtx.moveTo(x, y);
      else canvasCtx.lineTo(x, y);
    }
    canvasCtx.stroke();

    await runInference(resampled);
    overlayStatus.textContent = `Completed Sample: "${word}"`;
  } catch (err) {
    console.error("Failed to load sample:", err);
    overlayStatus.textContent = "Sample test failed";
  }
});

// Startup initialization
window.addEventListener("DOMContentLoaded", () => {
  initProbRows();
  drawWaveform();
  initONNX();
});
