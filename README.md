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

<table>
<tr>
<td width="50%" valign="top">

### 🎙️ Live Testing Studio
- **1.2s Push-to-Talk** & **Continuous Stream** mic modes
- **10 Target Keywords** (`yes`, `no`, `up`, `down`, `left`, `right`, `on`, `off`, `stop`, `go`)
- Real-time waveform, confidence meters & inference latency
- [**Open Studio →**](https://aerovoice.vercel.app/studio)

</td>
<td width="50%" valign="top">

### ⚡ Edge Hardware Budget
- **Model Size:** `140.5 KB` INT8 ONNX (`< 256 KB` target)
- **Median Latency ($P_{50}$):** `11.57 ms` (`< 50 ms` target)
- **Top-1 Accuracy:** `92.07%` (3,883 speaker-disjoint samples)
- **Top-2 Accuracy:** `96.34%`

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 📊 Benchmarks
- Speaker-disjoint evaluation across unseen speakers
- Confusion matrix & latency distribution plots
- Hardware budget compliance breakdown
- [**View Benchmarks →**](https://aerovoice.vercel.app/benchmarks)

</td>
<td width="50%" valign="top">

### 🧠 Architecture
- **BC-ResNet-3** (`21.5K` params) with Conv1D Mel-Spectrogram front-end
- Side-by-side comparison vs `BC-ResNet-1`, `DS-CNN`, and `KWT-1`
- Zero-backend browser inference via WebAssembly
- [**Explore Architecture →**](https://aerovoice.vercel.app/architecture)

</td>
</tr>
</table>

---

## Model Comparison

| Model | Params | INT8 Size | GSC-v2 Top-1 | Latency (CPU / Cortex-M4) |
| :--- | :---: | :---: | :---: | :---: |
| **BC-ResNet-3** | **21.5 K** | **38 KB** | **97.8%** | **3.2 ms / 28 ms** |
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
