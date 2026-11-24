"""Detailed Keyword Accuracy Evaluation Script"""
import os
import re
import hashlib
import soundfile as sf
import numpy as np
import torch

from train import BCResNet3, LogMelFeatureExtractor, TARGET_WORDS, LABEL_MAP

def get_speaker_hash(filename):
    spk = re.sub(r'_nohash_.*$', '', os.path.basename(filename))
    return int(hashlib.sha1(spk.encode('utf-8')).hexdigest(), 16) % 100

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load('checkpoints/best_bc_resnet3.pt', map_location=device, weights_only=False)
    model = BCResNet3(num_classes=12).to(device)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    fe = LogMelFeatureExtractor().to(device)

    data_dir = os.path.join('data', 'speech_commands_v2')
    word_accs = {}
    correct_target = 0
    total_target = 0

    for w in TARGET_WORDS:
        wdir = os.path.join(data_dir, w)
        files = [os.path.join(wdir, f) for f in os.listdir(wdir) if f.endswith('.wav')]
        test_files = [f for f in files if 10 <= get_speaker_hash(f) < 20]
        w_correct = 0
        w_total = 0
        for f in test_files:
            data, _ = sf.read(f, dtype='float32')
            if data.ndim > 1: data = data.mean(axis=1)
            if len(data) < 16000: data = np.pad(data, (0, 16000 - len(data)))
            else: data = data[:16000]

            t = torch.from_numpy(data).unsqueeze(0).to(device)
            with torch.no_grad():
                spec = fe(t)
                logits = model(spec)
                pred = logits.argmax(dim=-1).item()
                if pred == LABEL_MAP[w]:
                    w_correct += 1
                w_total += 1
        word_accs[w] = (w_correct / w_total) * 100.0 if w_total > 0 else 0.0
        correct_target += w_correct
        total_target += w_total

    print('=' * 65)
    print('  🎯 EVALUATION STRICTLY ON TARGET KEYWORDS (UNSEEN SPEAKERS)')
    print('=' * 65)
    for w, acc in word_accs.items():
        bar = '█' * int(acc / 5)
        print(f'  • Keyword \"{w:<6}\" Accuracy : [{bar:<20}] {acc:5.2f}%')
    overall_target = (correct_target / total_target) * 100.0
    print('-' * 65)
    print(f'  ⭐ Overall Wake Word Spotting Accuracy: {overall_target:.2f}% ({correct_target}/{total_target})')
    print('=' * 65)

if __name__ == '__main__':
    main()
