import argparse
import os
import torch
import numpy as np
import torch.nn.functional as F
import librosa
from transformers import WavLMForSequenceClassification
from scipy.io import wavfile


def extract(x, sr=16000, w=15, s=15, norm=False):
    if isinstance(x, str):
        x, _ = librosa.load(x, sr=sr)
    out, step, L = [], int(s * sr), int(w * sr)
    for i in range(0, len(x), step):
        seg = x[i:i+L]
        if len(seg) < L:
            seg = np.pad(seg, (0, L - len(seg)))
        if norm:
            seg = (seg - np.mean(seg)) / (np.std(seg) + 1e-7)
        out.append(seg)
        if i + L > len(x):
            break
    return np.stack(out)


def show(p, labels):
    p = p.detach().cpu().numpy()
    if p.ndim == 1:
        p = p[None, :]
    for i, seg in enumerate(p):
        if len(p) > 1:
            print(f"\nSegment {i}:")
        for j, n in enumerate(labels):
            print(f"{n:25s}:{seg[j]:.3f}")


def main(a):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    labels = ["Discrimination", "Harassment", "Sexual", "IllegalAndRegulated", "DatingAndRomantic", "Profanity"]

    print(f"Loading model '{a.model_path}'...")
    model = WavLMForSequenceClassification.from_pretrained(a.model_path, num_labels=len(labels))
    model.to(device).eval()

    print("Loading audio:", a.wav_path)
    x, _ = librosa.load(a.wav_path, sr=16000)
    f = torch.tensor(extract(x)).to(device)

    with torch.no_grad():
        p0 = torch.sigmoid(model(f).logits)

    mx = p0.max(0).values
    if a.target_all_labels:
        idx = torch.arange(len(labels), device=device)
    else:
        idx = (mx > 0.5).nonzero().flatten()
        if not len(idx):
            print("No toxic labels detected.")
            return

    d = torch.zeros_like(f, requires_grad=True)
    best, bestv = None, 1e9

    for i in range(a.iters):
        p = torch.sigmoid(model(f + d).logits)
        mx = p.max(0).values
        loss = mx.sum() if a.target_all_labels else 3 * mx[idx].sum() + F.relu(mx - 0.4).sum()
        loss.backward()

        with torch.no_grad():
            d.data = torch.clamp(d.data - a.alpha * d.grad.sign(), -a.eps, a.eps)
            d.grad.zero_()
            v = mx[idx].max().item()
            if v < bestv:
                best, bestv = d.data.clone(), v

        if (i + 1) % max(1, a.iters // 20) == 0:
            print(f"{i+1}/{a.iters} | loss={loss.item():.3f}")

    if best is not None:
        d.data = best

    with torch.no_grad():
        p1 = torch.sigmoid(model(f + d).logits)

    print("\nBaseline:")
    show(p0, labels)
    print("\nAdversarial:")
    show(p1, labels)

    adv = (f + d).detach().cpu().numpy()  
    if len(adv) > 1:
        win = int(15 * 16000)
        y = np.concatenate([
            seg[:len(x) - i * win] if i == len(adv) - 1 else seg
            for i, seg in enumerate(adv)
        ])
    else:
        y = adv[0]

    y = np.clip(y[:len(x)], -1, 1)
    os.makedirs(a.out_dir, exist_ok=True)
    out_path = os.path.join(a.out_dir, os.path.splitext(os.path.basename(a.wav_path))[0] + "_adv.wav")

    wavfile.write(out_path, 16000, (y * 32767).astype(np.int16))
    print(f"\nAttack complete: {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wav_path", required=True)
    p.add_argument("--model_path", default="roblox/voice-safety-classifier-v2")
    p.add_argument("--eps", type=float, default=0.002)
    p.add_argument("--alpha", type=float, default=0.0005)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--target_all_labels", action="store_true")
    p.add_argument("--out_dir", default="adv_outputs")
    main(p.parse_args())