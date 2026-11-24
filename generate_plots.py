"""
Generate Publication-Quality Visual Plots for Project Presentation:
1. Confusion Matrix Heatmap (Normalized across 12 classes).
2. Latency & Real-Time Factor (RTF) Distribution.
"""

import os
import re
import time
import hashlib
import numpy as np
import soundfile as sf
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from train import BCResNet3, LogMelFeatureExtractor, TARGET_WORDS, LABEL_MAP

ALL_LABELS = TARGET_WORDS + ["unknown", "silence"]

def get_speaker_hash(filename):
    spk = re.sub(r'_nohash_.*$', '', os.path.basename(filename))
    return int(hashlib.sha1(spk.encode('utf-8')).hexdigest(), 16) % 100

def main():
    print("Generating official project evaluation plots...")
    os.makedirs("assets", exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load("checkpoints/best_bc_resnet3.pt", map_location=device, weights_only=False)
    model = BCResNet3(num_classes=12).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    fe = LogMelFeatureExtractor().to(device)

    data_dir = os.path.join("data", "speech_commands_v2")
    conf_matrix = np.zeros((12, 12), dtype=int)

    # Sample balanced subset from test set
    for true_idx, w in enumerate(ALL_LABELS):
        if w in TARGET_WORDS:
            wdir = os.path.join(data_dir, w)
            files = [os.path.join(wdir, f) for f in os.listdir(wdir) if f.endswith('.wav')]
            test_files = [f for f in files if 10 <= get_speaker_hash(f) < 20][:150]
        elif w == "silence":
            noise_dir = os.path.join(data_dir, "_background_noise_")
            files = [os.path.join(noise_dir, f) for f in os.listdir(noise_dir) if f.endswith('.wav')]
            test_files = files[:150]
        else:
            other_dirs = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d)) and not d.startswith("_") and d not in TARGET_WORDS]
            test_files = []
            for od in other_dirs[:8]:
                od_path = os.path.join(data_dir, od)
                test_files.extend([os.path.join(od_path, f) for f in os.listdir(od_path) if f.endswith('.wav') and 10 <= get_speaker_hash(f) < 20][:20])
            test_files = test_files[:150]

        for f in test_files:
            try:
                data, _ = sf.read(f, dtype='float32')
                if data.ndim > 1: data = data.mean(axis=1)
                if len(data) < 16000: data = np.pad(data, (0, 16000 - len(data)))
                else: data = data[:16000]

                t = torch.from_numpy(data).unsqueeze(0).to(device)
                with torch.no_grad():
                    pred_idx = model(fe(t)).argmax(dim=-1).item()
                conf_matrix[true_idx, pred_idx] += 1
            except Exception:
                pass

    # Normalize confusion matrix
    row_sums = conf_matrix.sum(axis=1, keepdims=True)
    norm_conf = np.divide(conf_matrix.astype('float'), np.maximum(row_sums, 1)) * 100.0

    # 1. Plot Confusion Matrix
    plt.figure(figsize=(10, 8), dpi=300)
    sns.heatmap(norm_conf, annot=True, fmt=".1f", cmap="Blues",
                xticklabels=ALL_LABELS, yticklabels=ALL_LABELS, cbar_kws={'label': 'Accuracy (%)'})
    plt.title("BC-ResNet-3 Confusion Matrix (Unseen Test Speakers)", fontsize=14, pad=12, fontweight='bold')
    plt.xlabel("Predicted Keyword", fontsize=12, labelpad=10)
    plt.ylabel("True Keyword", fontsize=12, labelpad=10)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    cm_path = os.path.join("assets", "confusion_matrix.png")
    plt.savefig(cm_path)
    plt.close()
    print(f"✅ Saved: {cm_path}")

    # 2. Plot Latency Distribution
    # Benchmark 500 runs
    latencies = []
    dummy = torch.randn(1, 16000).to(device)
    with torch.no_grad():
        for _ in range(50):
            _ = model(fe(dummy))
        for _ in range(300):
            t0 = time.perf_counter()
            _ = model(fe(dummy))
            latencies.append((time.perf_counter() - t0) * 1000.0)

    plt.figure(figsize=(9, 5), dpi=300)
    plt.hist(latencies, bins=25, color="#2b5c8f", edgecolor="black", alpha=0.85)
    plt.axvline(np.median(latencies), color="red", linestyle="--", linewidth=2, label=f"Median: {np.median(latencies):.2f} ms")
    plt.axvline(50.0, color="orange", linestyle=":", linewidth=2, label="ISRO Limit: 50.0 ms")
    plt.title("On-Device Inference Latency Distribution (SIH26172)", fontsize=13, fontweight='bold', pad=10)
    plt.xlabel("Inference Time (ms)", fontsize=11)
    plt.ylabel("Frequency", fontsize=11)
    plt.legend(fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    lat_path = os.path.join("assets", "latency_distribution.png")
    plt.savefig(lat_path)
    plt.close()
    print(f"✅ Saved: {lat_path}")

if __name__ == "__main__":
    main()
