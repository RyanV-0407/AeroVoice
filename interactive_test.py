"""
Production Interactive Voice Tester for USB Headphone & Laptop Mics
Fixed: Records at device native sample rate (e.g. 44.1kHz / 48kHz) and resamples to 16kHz
Handles quiet USB headphone microphones with automatic dynamic gain.
"""

import sys
import time
import sounddevice as sd
import numpy as np
import scipy.signal as signal
import onnxruntime as ort
import torch
from train import LogMelFeatureExtractor, TARGET_WORDS

LABELS = TARGET_WORDS + ["unknown", "silence"]

def choose_device():
    print("=" * 65)
    print("  🎙️ CHOOSE YOUR MICROPHONE")
    print("=" * 65)
    print("  [1] Headphone Microphone (5- USB Audio Device)")
    print("  [2] Laptop Built-in Microphone (Realtek Audio)")
    print("=" * 65)
    choice = input("Select [1] for Headphone or [2] for Laptop Mic (Press ENTER for [1]): ").strip()
    if choice == '2':
        return 10, "Laptop Realtek Mic"
    return 9, "Headphone USB Mic"

def record_audio(device_id, duration_sec=1.2, target_sr=16000):
    dev_info = sd.query_devices(device_id)
    native_sr = int(dev_info.get('default_samplerate', 44100))
    samples_to_rec = int(native_sr * duration_sec)

    audio_raw = sd.rec(samples_to_rec, samplerate=native_sr, channels=1, dtype='float32', device=device_id)
    sd.wait()
    audio_raw = audio_raw.flatten()

    # Resample to 16000 Hz if needed
    if native_sr != target_sr:
        num_target_samples = int(len(audio_raw) * target_sr / native_sr)
        audio_16k = signal.resample(audio_raw, num_target_samples)
    else:
        audio_16k = audio_raw

    return audio_16k

def main():
    mic_device, dev_name = choose_device()
    print(f"\n✅ Active Microphone: {dev_name}")
    print("Available Target Keywords: YES, NO, UP, DOWN, LEFT, RIGHT, ON, OFF, STOP, GO")
    print("=" * 65)

    fe = LogMelFeatureExtractor()
    session = ort.InferenceSession("deploy/bc_resnet3_int8.onnx", providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    while True:
        try:
            cmd = input("\n👉 Press [ENTER] and speak your keyword (or 's' to switch mic, 'q' to quit): ")
            if cmd.strip().lower() == 'q':
                break
            if cmd.strip().lower() == 's':
                mic_device, dev_name = choose_device()
                print(f"Switched to: {dev_name}")
                continue

            print("🔴 RECORDING for 1.2 seconds... SPEAK NOW!")
            audio_16k = record_audio(mic_device, duration_sec=1.2, target_sr=16000)

            peak = np.max(np.abs(audio_16k))
            print(f"🎤 Audio Level: {peak:.4f}" + (" (Clean signal)" if peak > 0.05 else " (Soft/Quiet)"))

            # Center 1.0 second (16000 samples)
            if len(audio_16k) > 16000:
                start = (len(audio_16k) - 16000) // 2
                audio_1s = audio_16k[start:start + 16000]
            else:
                audio_1s = np.pad(audio_16k, (0, 16000 - len(audio_16k)))

            # Dynamic Automatic Gain Control (Normalizes speech to standard volume)
            if peak > 0.001:
                audio_1s = (audio_1s / (peak + 1e-6)) * 0.90
            else:
                print("⚠️ No sound heard! Please check your headset's physical mute switch.")

            tensor_1s = torch.from_numpy(audio_1s).unsqueeze(0).float()
            with torch.no_grad():
                spec = fe(tensor_1s).numpy().astype(np.float32)

            logits = session.run(None, {input_name: spec})[0][0]
            exp_l = np.exp(logits - np.max(logits))
            probs = exp_l / np.sum(exp_l)

            top_indices = np.argsort(probs)[::-1]
            best_idx = top_indices[0]
            best_word = LABELS[best_idx]
            best_conf = probs[best_idx] * 100.0

            print("\n" + "=" * 45)
            if best_word in TARGET_WORDS and best_conf > 40.0:
                print(f"  🌟 DETECTED KEYWORD: '{best_word.upper()}' ({best_conf:.1f}% confidence)")
                print("  🚀 [Action]: Lossless Audio Handoff Activated!")
            else:
                print(f"  Recognized as: '{best_word}' ({best_conf:.1f}% confidence)")
            print("=" * 45)

            print("Top 3 Predictions:")
            for rank in range(3):
                idx = top_indices[rank]
                w = LABELS[idx]
                p = probs[idx] * 100.0
                bar = "█" * int(p / 5)
                print(f"  {rank+1}. {w:<8} [{bar:<20}] {p:5.1f}%")

        except KeyboardInterrupt:
            break

    print("\nTest completed.")

if __name__ == "__main__":
    main()
