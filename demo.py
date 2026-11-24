"""
Real-Time Keyword Spotting Live Microphone & Simulation Demo (SIH26172)
Uses the quantized ONNX INT8 BC-ResNet-3 engine with circular ring buffer.
Supports:
1. 'live': Real-time live microphone stream with trigger VU meter.
2. 'test_audio': Plays or feeds a sample from the test set.
"""

import sys
import time
import argparse
import numpy as np
import soundfile as sf
import onnxruntime as ort

from train import LogMelFeatureExtractor, TARGET_WORDS
import torch

LABELS = TARGET_WORDS + ["unknown", "silence"]

class CircularRingBuffer:
    def __init__(self, capacity=32000):
        self.capacity = capacity
        self.buffer = np.zeros(capacity, dtype=np.float32)
        self.idx = 0

    def write(self, chunk):
        chunk = np.asarray(chunk, dtype=np.float32).flatten()
        n = len(chunk)
        if n >= self.capacity:
            self.buffer[:] = chunk[-self.capacity:]
            self.idx = 0
        else:
            end = (self.idx + n) % self.capacity
            if self.idx + n <= self.capacity:
                self.buffer[self.idx:self.idx + n] = chunk
            else:
                p1 = self.capacity - self.idx
                self.buffer[self.idx:] = chunk[:p1]
                self.buffer[:end] = chunk[p1:]
            self.idx = end

    def get_latest(self, n=16000):
        start = (self.idx - n) % self.capacity
        if start + n <= self.capacity:
            return self.buffer[start:start + n].copy()
        else:
            p1 = self.capacity - start
            p2 = n - p1
            out = np.empty(n, dtype=np.float32)
            out[:p1] = self.buffer[start:]
            out[p1:] = self.buffer[:p2]
            return out

def run_live():
    try:
        import sounddevice as sd
    except ImportError:
        print("Please install sounddevice: pip install sounddevice")
        return

    onnx_path = "deploy/bc_resnet3_int8.onnx"
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    fe = LogMelFeatureExtractor()
    ring_buf = CircularRingBuffer(capacity=32000)

    sample_rate = 16000
    hop_samples = 800  # 50 ms hop

    print("=" * 70)
    print("  🎙️ REAL-TIME ON-DEVICE KEYWORD SPOTTING DEMO (SIH26172 - ISRO)")
    print("  Engine: INT8 Quantized BC-ResNet-3 (140.5 KB)")
    print("  Target Keywords: YES, NO, UP, DOWN, LEFT, RIGHT, ON, OFF, STOP, GO")
    print("  [Listening to microphone... Speak clearly. Press Ctrl+C to stop]")
    print("=" * 70)

    last_trigger_time = 0.0
    debounce_sec = 0.8

    def audio_callback(indata, frames, time_info, status):
        ring_buf.write(indata[:, 0])

    with sd.InputStream(samplerate=sample_rate, channels=1, blocksize=hop_samples, callback=audio_callback):
        while True:
            t0 = time.perf_counter()
            audio_1s = ring_buf.get_latest(16000)
            tensor_1s = torch.from_numpy(audio_1s).unsqueeze(0).float()

            with torch.no_grad():
                spec = fe(tensor_1s).numpy().astype(np.float32)

            logits = session.run(None, {input_name: spec})[0][0]
            # Softmax
            exp_l = np.exp(logits - np.max(logits))
            probs = exp_l / np.sum(exp_l)

            pred_idx = int(np.argmax(probs))
            conf = probs[pred_idx]
            label = LABELS[pred_idx]
            lat = (time.perf_counter() - t0) * 1000.0

            bar_len = int(conf * 20)
            bar = "█" * bar_len + "░" * (20 - bar_len)

            now = time.time()
            triggered = False
            if label in TARGET_WORDS and conf >= 0.70 and (now - last_trigger_time > debounce_sec):
                triggered = True
                last_trigger_time = now

            status_str = f"🚀 [ACTIVATED: '{label.upper()}'] ──▶ Lossless Audio Handoff Initiated!" if triggered else "Monitoring..."
            sys.stdout.write(f"\rLatency: {lat:4.1f}ms | Pred: {label:<7} [{bar}] {conf*100:5.1f}% | {status_str:<50}")
            sys.stdout.flush()
            time.sleep(0.04)

def run_test_sample(sample_path):
    onnx_path = "deploy/bc_resnet3_int8.onnx"
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    fe = LogMelFeatureExtractor()

    data, sr = sf.read(sample_path, dtype='float32')
    if data.ndim > 1:
        data = data.mean(axis=1)
    if len(data) < 16000:
        data = np.pad(data, (0, 16000 - len(data)))
    else:
        data = data[:16000]

    tensor_1s = torch.from_numpy(data).unsqueeze(0).float()
    with torch.no_grad():
        spec = fe(tensor_1s).numpy().astype(np.float32)

    logits = session.run(None, {input_name: spec})[0][0]
    exp_l = np.exp(logits - np.max(logits))
    probs = exp_l / np.sum(exp_l)

    print("\n" + "=" * 60)
    print(f"Prediction for: {sample_path}")
    print("=" * 60)
    for i, (w, p) in enumerate(zip(LABELS, probs)):
        bar = "█" * int(p * 25)
        print(f" {w:<8} : [{bar:<25}] {p*100:5.2f}%")
    print("=" * 60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="live", choices=["live", "test"])
    parser.add_argument("--wav", type=str, default="")
    args = parser.parse_args()

    if args.mode == "test" and args.wav:
        run_test_sample(args.wav)
    else:
        try:
            run_live()
        except KeyboardInterrupt:
            print("\n\nStopped.")
