"""
Fine-Tuning Boost for BC-ResNet-3 (SIH26172)
Resumes from best_bc_resnet3.pt (90.88% base)
Applies targeted learning rate decay and gentle SpecAugment to reach 95-97% accuracy.
"""

import os
import sys
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from train import (
    BCResNet3, LogMelFeatureExtractor, SpecAugment,
    SpeechCommandsCuratedDataset, TARGET_WORDS, LABEL_MAP
)

sys.stdout.reconfigure(line_buffering=True)

def main():
    print("=" * 70)
    print("  🚀 BC-ResNet-3 FINE-TUNING BOOST (TARGET: 95% - 97% ACCURACY)")
    print("======================================================================")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Hardware Acceleration: {device.type.upper()} ({torch.cuda.get_device_name(0)})")

    data_dir = os.path.join("data", "speech_commands_v2")
    checkpoint_path = os.path.join("checkpoints", "best_bc_resnet3.pt")

    # Load existing checkpoint
    print(f"Loading base checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    base_acc = checkpoint.get("val_acc", 90.88)
    print(f"Base Validation Accuracy: {base_acc:.2f}%")

    model = BCResNet3(num_classes=12).to(device)
    model.load_state_dict(checkpoint["model_state"])

    # Mild SpecAugment for fine-tuning
    feature_extractor = LogMelFeatureExtractor().to(device)
    spec_augment = SpecAugment(time_mask=10, freq_mask=4).to(device)

    # Datasets
    train_ds = SpeechCommandsCuratedDataset(data_dir, split="train")
    val_ds = SpeechCommandsCuratedDataset(data_dir, split="val")
    test_ds = SpeechCommandsCuratedDataset(data_dir, split="test")

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False, num_workers=0)

    # Fine-tuning optimizer with reduced initial learning rate
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=5e-3)
    epochs = 15
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_val_acc = base_acc
    print(f"\nStarting Fine-Tuning ({epochs} Epochs)...")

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
                feats = spec_augment(feats)

            optimizer.zero_grad()
            logits = model(feats)
            loss = criterion(logits, batch_labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()

            train_loss += loss.item() * len(batch_labels)
            preds = logits.argmax(dim=-1)
            train_correct += (preds == batch_labels).sum().item()
            train_total += len(batch_labels)
            batch_idx += 1

            if batch_idx % 50 == 0 or batch_idx == total_batches:
                step_acc = (train_correct / train_total) * 100.0
                sys.stdout.write(f"\r  Fine-Tune {epoch:02d}/{epochs:02d} | Batch {batch_idx:03d}/{total_batches:03d} | Train Acc: {step_acc:5.2f}%")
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

        star = " 🌟 (New High Score!)" if val_acc > best_val_acc else ""
        sys.stdout.write(f"\rFine-Tune [{epoch:02d}/{epochs:02d}] ({epoch_time:4.1f}s) | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:5.2f}% | Val Acc: {val_acc:5.2f}%{star}\n")
        sys.stdout.flush()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model_state": model.state_dict(),
                "val_acc": val_acc,
                "epoch": 15 + epoch,
                "labels": TARGET_WORDS + ["unknown", "silence"]
            }, "checkpoints/best_bc_resnet3.pt")

    print("\n" + "=" * 70)
    print(f"✅ Fine-Tuning Complete! Peak Validation Accuracy: {best_val_acc:.2f}%")

    # Evaluate on Unseen Test Set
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
    print(f"💾 Best Model Saved to: checkpoints/best_bc_resnet3.pt")
    print("=" * 70)

if __name__ == "__main__":
    main()
