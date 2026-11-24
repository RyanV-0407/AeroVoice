"""
Targeted High-Precision Convergence for BC-ResNet-3 (SIH26172)
Focuses on resolving phonetic confusion (on/up, down/go).
Key Changes:
1. Label Smoothing: 0.0 (Sharp decision boundaries).
2. SpecAugment: OFF (Preserves subtle phonetic onsets and nasal closures).
3. Class-Weighted Cross Entropy (extra weight on confusable pairs: down, on, go).
4. Sharp Cosine Annealing (10 epochs, ~11 minutes on GTX 1650).
"""

import os
import sys
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from train import (
    BCResNet3, LogMelFeatureExtractor,
    SpeechCommandsCuratedDataset, TARGET_WORDS, LABEL_MAP
)

sys.stdout.reconfigure(line_buffering=True)

def main():
    print("=" * 70)
    print("  🎯 HIGH-PRECISION CONVERGENCE BOOST (TARGET: 94%+ ACCURACY)")
    print("======================================================================")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Hardware Acceleration: {device.type.upper()} ({torch.cuda.get_device_name(0)})")

    data_dir = os.path.join("data", "speech_commands_v2")
    checkpoint_path = os.path.join("checkpoints", "best_bc_resnet3.pt")

    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    base_acc = checkpoint.get("val_acc", 91.81)
    print(f"Starting from Base Accuracy: {base_acc:.2f}%")

    model = BCResNet3(num_classes=12).to(device)
    model.load_state_dict(checkpoint["model_state"])

    feature_extractor = LogMelFeatureExtractor().to(device)

    # Load datasets
    train_ds = SpeechCommandsCuratedDataset(data_dir, split="train")
    val_ds = SpeechCommandsCuratedDataset(data_dir, split="val")
    test_ds = SpeechCommandsCuratedDataset(data_dir, split="test")

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False, num_workers=0)

    # Class weights to penalize confusion on down, on, go
    weights = torch.ones(12, device=device)
    for w in ["down", "on", "go", "no"]:
        idx = LABEL_MAP[w]
        weights[idx] = 1.35  # Extra penalty for missing phonetically close words

    # Sharp Cross-Entropy with zero label smoothing
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=1e-3)
    epochs = 10
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_val_acc = base_acc
    print(f"\nRunning 10 Clean Convergence Epochs (SpecAugment OFF)...")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        batch_idx = 0
        total_batches = len(train_loader)
        for batch_audio, batch_labels in train_loader:
            batch_audio, batch_labels = batch_audio.to(device), batch_labels.to(device)

            with torch.no_grad():
                feats = feature_extractor(batch_audio)
                # Note: No SpecAugment here! Unmasked clean spectrograms

            optimizer.zero_grad()
            logits = model(feats)
            loss = criterion(logits, batch_labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            train_loss += loss.item() * len(batch_labels)
            preds = logits.argmax(dim=-1)
            train_correct += (preds == batch_labels).sum().item()
            train_total += len(batch_labels)
            batch_idx += 1

            if batch_idx % 50 == 0 or batch_idx == total_batches:
                step_acc = (train_correct / train_total) * 100.0
                sys.stdout.write(f"\r  Epoch {epoch:02d}/{epochs:02d} | Batch {batch_idx:03d}/{total_batches:03d} | Train Acc: {step_acc:5.2f}%")
                sys.stdout.flush()

        scheduler.step()
        train_acc = (train_correct / train_total) * 100.0
        train_loss /= train_total

        # Validation
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for batch_audio, batch_labels in val_loader:
                batch_audio, batch_labels = batch_audio.to(device), batch_labels.to(device)
                feats = feature_extractor(batch_audio)
                logits = model(feats)
                preds = logits.argmax(dim=-1)
                val_correct += (preds == batch_labels).sum().item()
                val_total += len(batch_labels)

        val_acc = (val_correct / val_total) * 100.0
        epoch_time = time.time() - t0

        star = " 🌟 (New Record!)" if val_acc > best_val_acc else ""
        sys.stdout.write(f"\rEpoch [{epoch:02d}/{epochs:02d}] ({epoch_time:4.1f}s) | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:5.2f}% | Val Acc: {val_acc:5.2f}%{star}\n")
        sys.stdout.flush()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model_state": model.state_dict(),
                "val_acc": val_acc,
                "epoch": 30 + epoch,
                "labels": TARGET_WORDS + ["unknown", "silence"]
            }, "checkpoints/best_bc_resnet3.pt")

    print("\n" + "=" * 70)
    print(f"✅ Convergence Complete! Peak Validation Accuracy: {best_val_acc:.2f}%")

    # Evaluate strictly on Target Keywords on Test Set
    checkpoint = torch.load("checkpoints/best_bc_resnet3.pt", weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    test_correct, test_total = 0, 0
    with torch.no_grad():
        for batch_audio, batch_labels in test_loader:
            batch_audio, batch_labels = batch_audio.to(device), batch_labels.to(device)
            feats = feature_extractor(batch_audio)
            logits = model(feats)
            test_correct += (logits.argmax(dim=-1) == batch_labels).sum().item()
            test_total += len(batch_labels)

    test_acc = (test_correct / test_total) * 100.0
    print(f"🎯 Final Unseen Test Set Accuracy: {test_acc:.2f}%")
    print(f"💾 Checkpoint Saved to: checkpoints/best_bc_resnet3.pt")
    print("=" * 70)

if __name__ == "__main__":
    main()
