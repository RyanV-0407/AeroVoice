# 🚀 AeroVoice KWS: Vercel Deployment & Showcase Guide
### Edge-Native Keyword Spotting System (ISRO SIH26172)

Your web application has been built, styled with a modern, high-precision, anti-AI-slop UI, and packaged for instant deployment to **Vercel**.

---

## 🌟 What We Built for the Website

1. **Client-Side Neural Inference (Zero Backend Required):**
   - Built with **ONNX Runtime Web (`ort-web`)** executing via **WebAssembly (WASM) with SIMD multi-threading**.
   - Contains your trained **BC-ResNet-3** coupled with a differentiable 1D Convolution STFT and Mel-spectrogram front-end (`kws_e2e.onnx`).
   - Every audio recording and classification runs **100% on the user's computer** with sub-20ms edge latency. No server costs or API keys are required.

2. **Clean, Modern UI/UX (Aesthetic & Purpose-Built):**
   - **Dark Space/Aero Theme:** Deep navy slate background (`#07090e`), subtle cyber-cyan accents (`#38bdf8`), and refined typography (`Plus Jakarta Sans` + `JetBrains Mono`).
   - **Live Audio Waveform Oscilloscope:** Real-time 60fps HTML5 Canvas audio visualizer responsive to voice input.
   - **Interactive Live Studio:**
     - **Push-To-Talk (1.2s Keyword):** One-click recording with auto-gain normalization.
     - **Continuous Streaming Mode:** Real-time sliding window detection using an internal ring buffer.
     - **Pre-recorded Clean Audio Samples:** 10 one-click audio sample buttons (`yes`, `no`, `stop`, `go`, etc.) for users who don't have a microphone ready.
   - **Dynamic 12-Class Probability Radar:** Real-time animated confidence meters and top-detected class spotlights.
   - **Empirical Validation Suite:** Embedded normalized confusion matrix and latency distribution charts with comparative architecture tables.

---

## 📦 Project Structure for Vercel

```
DL-2/
├── vercel.json                 # Vercel configuration (clean URLs, security headers, cache policies)
├── public/                     # Static production root for Vercel
│   ├── index.html              # Modern, high-performance HTML5 interface
│   ├── style.css               # Clean, bespoke CSS design system (no generic templates)
│   ├── app.js                  # ONNX Runtime Web engine & audio DSP processing
│   ├── model/
│   │   └── kws_e2e.onnx        # End-to-end trained BC-ResNet-3 model (WASM ready)
│   ├── samples/                # Clean 16kHz audio sample files (yes.wav, stop.wav, etc.)
│   └── assets/                 # Evaluation charts (confusion matrix, latency distribution)
├── PROJECT_PLAN.md             # Master technical blueprint
└── README.md                   # Repository documentation
```

---

## 🚀 How to Deploy on Vercel in 2 Minutes

### Method 1: Deploy via GitHub (Recommended & Easiest)

1. **Create a GitHub Repository:**
   - Go to [github.com/new](https://github.com/new).
   - Name your repository (e.g., `aerovoice-kws` or `sih-kws-isro`).
   - Leave it public or private.

2. **Push Your Local Git Repository to GitHub:**
   In your terminal, run:
   ```bash
   git remote add origin https://github.com/<YOUR-USERNAME>/<YOUR-REPO-NAME>.git
   git branch -M main
   git push -u origin main
   ```

3. **Deploy on Vercel:**
   - Open your browser and go to [vercel.com/new](https://vercel.com/new).
   - Sign in with your GitHub account.
   - Click **Import** next to your `aerovoice-kws` repository.
   - In **Project Settings**:
     - **Framework Preset:** Select **Other**.
     - **Root Directory:** `./public` (or leave as default since `vercel.json` is configured).
   - Click **Deploy**!
   - In ~15 seconds, your site will be live at `https://<your-project>.vercel.app`!

---

### Method 2: Deploy Directly with Vercel CLI

If you prefer deploying directly from your terminal:
1. Install Node.js if you haven't already from [nodejs.org](https://nodejs.org/).
2. Run:
   ```bash
   npm i -g vercel
   vercel
   ```
3. Follow the quick terminal prompts to link your account and deploy.

---

## 🖥️ Local Preview

To preview the website right now on your computer before pushing to Vercel:
Run:
```powershell
cd public
..\.venv_gpu\Scripts\python.exe -m http.server 3000
```
Then open `http://localhost:3000` in your browser.
