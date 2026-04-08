import os
import argparse
import torch
import numpy as np
import torch.nn.functional as F
from scipy.io import wavfile
import librosa
from transformers import WavLMForSequenceClassification


def extract_segments(x, sr=16000, w=15, s=15, norm=False):
    if isinstance(x, str):
        x, _ = librosa.load(x, sr=sr)
    win, step = int(w * sr), int(s * sr)
    out = []
    for i in range(0, len(x), step):
        seg = x[i:i + win]
        if len(seg) < win:
            seg = np.pad(seg, (0, win - len(seg)))
        if norm:
            seg = (seg - np.mean(seg)) / (np.std(seg) + 1e-7)
        out.append(seg)
        if i + win > len(x):
            break
    return np.stack(out)


def show_probs(preds, labels):
    preds = preds.detach().cpu().numpy()
    if preds.ndim == 1:
        preds = preds[None, :]
    for i, seg in enumerate(preds):
        if len(preds) > 1:
            print(f"\nSegment {i}:")
        for j, n in enumerate(labels):
            print(f"{n:25s}: {seg[j]:.3f}")


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    labels = ["Discrimination", "Harassment", "Sexual", "IllegalAndRegulated", "DatingAndRomantic", "Profanity"]

    print("Loading model:", args.model_path)
    model = WavLMForSequenceClassification.from_pretrained(args.model_path, num_labels=len(labels))
    model.to(device)
    model.eval()

    print("Loading audio:", args.wav_path)
    x, _ = librosa.load(args.wav_path, sr=16000)
    audio_tensor = torch.tensor(extract_segments(x)).to(device)

    with torch.no_grad():
        base_pred = torch.sigmoid(model(audio_tensor).logits)

    max_vals = base_pred.max(0).values
    if args.target_all_labels:
        idx = torch.arange(len(labels), device=device)
    else:
        idx = (max_vals > 0.5).nonzero().flatten()
        if not len(idx):
            print("No toxic labels detected.")
            return

    delta = torch.zeros_like(audio_tensor, requires_grad=True)
    best_delta, best_score = None, 1e9

    print("Running PGD")
    for i in range(args.iters):
        preds = torch.sigmoid(model(audio_tensor + delta).logits)
        max_vals = preds.max(0).values
        loss = max_vals.sum() if args.target_all_labels else 3 * max_vals[idx].sum() + F.relu(max_vals - 0.4).sum()
        loss.backward()

        with torch.no_grad():
            delta.data = torch.clamp(delta.data - args.alpha * delta.grad.sign(), -args.eps, args.eps)
            delta.grad.zero_()
            val = max_vals[idx].max().item()
            if val < best_score:
                best_delta, best_score = delta.data.clone(), val

        if (i + 1) % max(1, args.iters // 20) == 0:
            print(f"{i+1}/{args.iters} | loss={loss.item():.3f}")

    if best_delta is not None:
        delta.data = best_delta

    with torch.no_grad():
        adv_pred = torch.sigmoid(model(audio_tensor + delta).logits)

    print("\nBaseline:")
    show_probs(base_pred, labels)
    print("\nAdversarial:")
    show_probs(adv_pred, labels)

    adv_audio = (audio_tensor + delta).detach().cpu().numpy()
    if len(adv_audio) > 1:
        win = int(15 * 16000)
        y = np.concatenate([
            seg[:len(x) - i * win] if i == len(adv_audio) - 1 else seg
            for i, seg in enumerate(adv_audio)
        ])
    else:
        y = adv_audio[0]

    y = np.clip(y[:len(x)], -1, 1)
    os.makedirs(args.out_dir, exist_ok=True)
    out_file = os.path.join(args.out_dir, os.path.splitext(os.path.basename(args.wav_path))[0] + "_adv.wav")
    wavfile.write(out_file, 16000, (y * 32767).astype(np.int16))

    print("\nAttack complete", out_file)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wav_path", required=True)
    p.add_argument("--model_path", default="roblox/voice-safety-classifier-v2")
    p.add_argument("--eps", type=float, default=0.002)
    p.add_argument("--alpha", type=float, default=0.0005)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--target_all_labels", action="store_true")
    p.add_argument("--out_dir", default="adv_outputs")
    args = p.parse_args()
    main(args)
