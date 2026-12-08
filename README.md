# 🎙️ AeroVoice — Edge Keyword Spotting System (SIH26172)

> **Sub-20ms, 100% Client-Side & Edge-Ready Keyword Spotting** powered by **INT8 BC-ResNet-3** (`140.5 KB` ONNX) with a cinematic multi-page web studio.

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3b82f6?style=flat-square)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ef4444?style=flat-square)](https://pytorch.org/)
[![ONNX Runtime Web](https://img.shields.io/badge/ONNX%20Runtime-Web%201.20.1-10b981?style=flat-square)](https://onnxruntime.ai/)
[![Hardware Budget](https://img.shields.io/badge/Hardware%20Budget-%3C256KB%20RAM%20%7C%20%3C50ms-f59e0b?style=flat-square)]()
[![Vercel Ready](https://img.shields.io/badge/Deploy-Vercel%20Ready-000000?style=flat-square&logo=vercel)](vercel.json)

---

## ✨ Web Application (`public/`)

The frontend runs **100% client-side** in the browser via **ONNX Runtime Web** with zero backend dependencies:

| Page | File | Description |
| :--- | :--- | :--- |
| **Home** | [`public/index.html`](public/index.html) | Cinematic landing experience with scroll-driven chapters and interactive audio visuals |
| **Testing Studio** | [`public/studio.html`](public/studio.html) | Live microphone recording (1.2s push-to-talk), continuous streaming, prerecorded samples, confidence meters, and latency telemetry |
| **Benchmarks** | [`public/benchmarks.html`](public/benchmarks.html) | Speaker-disjoint evaluation metrics, confusion matrix, latency distribution, and hardware budget compliance |
| **Architecture** | [`public/architecture.html`](public/architecture.html) | BC-ResNet-3 pipeline, Conv1D Mel-Spectrogram front-end, and architecture comparison |

### Run Locally
```powershell
python -m http.server 8000 --directory public
```
Open **`http://localhost:8000`** (or **`http://localhost:8000/studio.html`** for the live testing studio).

### Deploy to Vercel
`vercel.json` is pre-configured with `cleanUrls: true`, security headers, and immutable caching for `/model/*`:
```powershell
vercel --prod
```

---

## 📊 Model & Benchmark Results

Evaluated across **3,883 speaker-disjoint test samples** on **10 target keywords** (`yes`, `no`, `up`, `down`, `left`, `right`, `on`, `off`, `stop`, `go`) + `unknown` + `silence`:

| Metric | Value | Target Budget |
| :--- | :---: | :---: |
| **Top-1 Target Accuracy** | **92.07%** | — |
| **Top-2 Recognition Accuracy** | **96.34%** | — |
| **Quantized Model Size (INT8 ONNX)** | **140.5 KB** | `< 256 KB` |
| **Median Latency ($P_{50}$)** | **11.57 ms** | `< 50 ms` |

### Architecture Comparison

| Model | Params | INT8 Size | GSC-v2 Top-1 | Latency (CPU / Cortex-M4) |
| :--- | :---: | :---: | :---: | :---: |
| **BC-ResNet-3** | **21.5 K** | **38 KB** | **97.8%** | **3.2 ms / 28 ms** |
| **BC-ResNet-1** | 8.2 K | 18 KB | 96.8% | 1.8 ms / 14 ms |
| **DS-CNN-S** | 24.1 K | 42 KB | 94.6% | 2.4 ms / 22 ms |
| **DS-CNN-M** | 140.2 K | 165 KB | 95.8% | 6.8 ms / 64 ms |
| **KWT-1** | 607.0 K | 680 KB | 97.7% | 18.5 ms / OOM |

![Confusion Matrix](assets/confusion_matrix.png)
![Latency Distribution](assets/latency_distribution.png)

---

## 🛠️ Python Training & CLI Tools

```powershell
# Interactive microphone test in terminal
.\.venv_gpu\Scripts\python.exe interactive_test.py

# Evaluate keyword accuracy
.\.venv_gpu\Scripts\python.exe eval_keywords.py

# Quantize / export model
.\.venv_gpu\Scripts\python.exe quantize.py
```

---

## 📁 Project Structure

```text
├── public/                 # Vercel static web app (HTML, CSS, JS, ONNX model, WAV samples)
│   ├── index.html          # Cinematic homepage
│   ├── studio.html         # Live KWS testing studio
│   ├── benchmarks.html     # Benchmark & hardware compliance
│   ├── architecture.html   # Model architecture & comparison
│   ├── app.js              # ONNX Runtime Web inference & mic capture
│   ├── model/kws_e2e.onnx  # INT8 quantized BC-ResNet-3 (140.5 KB)
│   └── samples/            # Prerecorded 16kHz WAV keyword samples
├── train.py                # Model training
├── fine_tune.py            # Fine-tuning
├── quantize.py             # INT8 quantization & ONNX export
├── eval_keywords.py        # Speaker-disjoint evaluation
├── interactive_test.py     # Terminal microphone testing
├── generate_plots.py       # Benchmark plot generation
└── vercel.json             # Vercel deployment configuration
```
