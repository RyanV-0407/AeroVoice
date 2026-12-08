<div align="center">

# AeroVoice

**Sub-20ms Client-Side Keyword Spotting (`BC-ResNet-3` · `140.5 KB` INT8 ONNX)**

[**Live Demo → aerovoice.vercel.app**](https://aerovoice.vercel.app)

[![Live](https://img.shields.io/badge/Live-aerovoice.vercel.app-000000?style=for-the-badge&logo=vercel)](https://aerovoice.vercel.app)
[![ONNX Runtime Web](https://img.shields.io/badge/ONNX_Runtime-Web_1.20.1-10b981?style=for-the-badge)](https://onnxruntime.ai/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ef4444?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-3b82f6?style=for-the-badge)](LICENSE)

</div>

---

## Overview

**AeroVoice** is an edge-optimized **Keyword Spotting (KWS)** system built to detect spoken voice commands under strict embedded hardware budgets (**`< 256 KB` model footprint** and **`< 50 ms` inference latency**).

### Why On-Device KWS?
- **Zero Cloud Dependency:** Audio never leaves the device—full privacy and offline operation.
- **Ultra-Low Latency:** `11.57 ms` median inference time vs. hundreds of milliseconds for cloud round-trips.
- **Tiny Footprint:** `140.5 KB` INT8 quantized ONNX model runs directly in the browser via WebAssembly or on edge microcontrollers.

---

## Dataset & Model

<table>
<tr>
<td width="50%" valign="top">

### 📦 Dataset
- **Source:** Google Speech Commands v2 (`16 kHz` mono PCM, 1s clips)
- **Classes (12):**
  - **10 Target Keywords:** `yes`, `no`, `up`, `down`, `left`, `right`, `on`, `off`, `stop`, `go`
  - **2 Auxiliary Classes:** `unknown`, `silence`
- **Evaluation Split:** **3,883 speaker-disjoint** test samples (strictly unseen speakers)

</td>
<td width="50%" valign="top">

### 🧠 Model (`BC-ResNet-3`)
- **Architecture:** Broadcasted Residual Network (`21.5K` parameters)
- **Front-End:** End-to-end Conv1D Mel-Spectrogram inside the ONNX graph (`[1, 16000]` raw PCM input)
- **Quantization:** INT8 ONNX (`140.5 KB`, `public/model/kws_e2e.onnx`)
- **Accuracy:** `92.07%` Top-1 · `96.34%` Top-2

</td>
</tr>
</table>

---

## Studio Modes & Pages

<table>
<tr>
<td width="50%" valign="top">

### 🎙️ Testing Studio ([`/studio`](https://aerovoice.vercel.app/studio))
- **Push-to-Talk (1.2s):** Records a 1.2s microphone clip, auto-gains, and predicts the keyword.
- **Continuous Stream:** Real-time sliding-window microphone inference with live waveform and confidence bars.
- **Prerecorded Samples:** One-click inference on bundled `16 kHz` WAV samples.

</td>
<td width="50%" valign="top">

### 🌐 Web Pages
- [**Home**](https://aerovoice.vercel.app) — Scroll-driven overview & interactive audio visuals
- [**Testing Studio**](https://aerovoice.vercel.app/studio) — Live mic & sample inference
- [**Benchmarks**](https://aerovoice.vercel.app/benchmarks) — Speaker-disjoint metrics & hardware budget compliance
- [**Architecture**](https://aerovoice.vercel.app/architecture) — BC-ResNet-3 pipeline & model comparison

</td>
</tr>
</table>

---

## Published Literature Baselines (GSC-v2 Reference)

> Reference numbers from KWS literature for comparison. Our exported end-to-end INT8 ONNX model (`kws_e2e.onnx`, including the Conv1D Mel-Spectrogram front-end) measures **`140.5 KB`**, **`92.07%` Top-1** (`96.34%` Top-2) on **3,883 speaker-disjoint samples**, and **`11.57 ms`** median latency.

| Model | Params | INT8 Size | GSC-v2 Top-1 | Latency (CPU / Cortex-M4) |
| :--- | :---: | :---: | :---: | :---: |
| **BC-ResNet-3 (Ours)** | **21.5 K** | **140.5 KB** | **92.07%** | **11.57 ms (ONNX)** |
| **BC-ResNet-1** | 8.2 K | 18 KB | 96.8% | 1.8 ms / 14 ms |
| **DS-CNN-S** | 24.1 K | 42 KB | 94.6% | 2.4 ms / 22 ms |
| **DS-CNN-M** | 140.2 K | 165 KB | 95.8% | 6.8 ms / 64 ms |
| **KWT-1** | 607.0 K | 680 KB | 97.7% | 18.5 ms / OOM |

---

## Visuals

<p align="center">
  <img src="assets/confusion_matrix.png" width="48%" alt="Confusion Matrix" />
  <img src="assets/latency_distribution.png" width="48%" alt="Latency Distribution" />
</p>

---

## Run Locally

```powershell
python -m http.server 8000 --directory public
```

Open `http://localhost:8000` in your browser.

### Python CLI Tools

```powershell
.\.venv_gpu\Scripts\python.exe interactive_test.py   # Live terminal mic test
.\.venv_gpu\Scripts\python.exe eval_keywords.py      # Speaker-disjoint evaluation
.\.venv_gpu\Scripts\python.exe quantize.py           # INT8 quantization & ONNX export
```
