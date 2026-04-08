# pgd_attack_roblx.py
"""
PGD attack script for Roblox voice safety classifier (v1).
This version avoids torchaudio (and torchcodec) by using scipy + resampy/scipy.signal.

Dependencies:
    pip install torch transformers scipy resampy

If you can't install resampy, the script will fall back to scipy.signal.resample_poly.
"""

import argparse
import os
import numpy as np
import torch
import torch.nn.functional as F
from transformers import Wav2Vec2FeatureExtractor, AutoModelForAudioClassification
from scipy.io import wavfile

# Try to import resampy for high-quality resampling; fallback to scipy.signal.resample_poly
try:
    import resampy
    _HAS_RESAMPY = True
except Exception:
    from scipy.signal import resample_poly
    _HAS_RESAMPY = False


def resample_array(x: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return x
    if _HAS_RESAMPY:
        return resampy.resample(x, orig_sr, target_sr)
    else:
        # Use polyphase resampling (good fallback)
        # compute integer up/down factors via ratio
        from math import gcd
        up = target_sr
        down = orig_sr
        g = gcd(up, down)
        up //= g
        down //= g
        return resample_poly(x, up, down)


def load_wav_as_mono_16k(path: str) -> torch.Tensor:
    """
    Load WAV using scipy.io.wavfile.read, return torch tensor [1, n_samples], float32 in [-1,1].
    Resamples to 16000 Hz if needed.
    """
    sr, wav = wavfile.read(path)  # wav: np.ndarray
    if wav.ndim > 1:
        # average channels -> mono
        wav = wav.mean(axis=1)

    # Convert to float32 in [-1,1]
    if np.issubdtype(wav.dtype, np.integer):
        if wav.dtype == np.int16:
            wav = wav.astype(np.float32) / 32768.0
        elif wav.dtype == np.int32:
            wav = wav.astype(np.float32) / 2147483648.0
        elif wav.dtype == np.uint8:
            wav = (wav.astype(np.float32) - 128.0) / 128.0
        else:
            wav = wav.astype(np.float32)
    else:
        wav = wav.astype(np.float32)

    # Resample if required (operate on numpy)
    if sr != 16000:
        wav = resample_array(wav, sr, 16000)
        sr = 16000

    # convert to torch tensor shaped [1, n_samples]
    wav_t = torch.from_numpy(wav).unsqueeze(0)
    return wav_t


def save_wav_from_tensor(path: str, tensor: torch.Tensor, sr: int = 16000):
    """
    Save a [1, n_samples] float32 tensor in [-1,1] to a 16-bit PCM WAV using scipy.
    Clips to [-1,1] and converts to int16.
    """
    arr = tensor.squeeze(0).cpu().numpy()
    # ensure in [-1,1]
    arr = np.clip(arr, -1.0, 1.0)
    int16 = (arr * 32767.0).astype(np.int16)
    wavfile.write(path, sr, int16)


def print_probs(probs, labels=None):
    p = probs.cpu().numpy().squeeze()
    if labels is None:
        for i, val in enumerate(p):
            print(f"label_{i}: {val:.4f}")
    else:
        for i, val in enumerate(p):
            name = labels[i] if i < len(labels) else f"label_{i}"
            print(f"{name:30s}: {val:.4f}")


def build_labels(model):
    cfg = model.config
    labels = None
    if hasattr(cfg, "id2label") and cfg.id2label:
        try:
            n = getattr(cfg, "num_labels", None)
            if n is None:
                # try infer
                keys = list(cfg.id2label.keys())
                int_keys = []
                for k in keys:
                    try:
                        int_keys.append(int(k))
                    except Exception:
                        pass
                n = max(int_keys) + 1 if int_keys else len(keys)
            labels = []
            for i in range(n):
                if str(i) in cfg.id2label:
                    labels.append(cfg.id2label[str(i)])
                elif i in cfg.id2label:
                    labels.append(cfg.id2label[i])
                else:
                    labels.append(f"label_{i}")
        except Exception:
            labels = None
    return labels


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = args.model_name

    print(f"Loading model '{model_name}'...")
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-base")
    model = AutoModelForAudioClassification.from_pretrained(model_name)
    model.to(device).eval()

    labels = build_labels(model)

    print("Loading WAV:", args.wav_path)
    wav = load_wav_as_mono_16k(args.wav_path)  # [1, n_samples], float32
    audio_numpy = wav.squeeze(0).cpu().numpy()

    inputs = feature_extractor(audio_numpy, sampling_rate=16000, return_tensors="pt")
    input_values = inputs["input_values"].to(device)
    orig = input_values.clone().detach()

    # baseline
    with torch.no_grad():
        outputs = model(input_values=input_values)
        logits = outputs.logits
        probs = torch.sigmoid(logits)

    print("\nBaseline probabilities:")
    print_probs(probs, labels)

    orig_preds = (probs > 0.5).float().to(device)
    print("\nOriginal predicted label vector (threshold 0.5):", orig_preds.cpu().numpy())

    eps = args.eps
    alpha = args.alpha
    iters = args.iters

    print(f"\nRunning PGD: eps={eps}, alpha={alpha}, iters={iters} (device={device})")
    x = orig.clone().detach().requires_grad_(True).to(device)

    for i in range(iters):
        outputs = model(input_values=x)
        logits = outputs.logits
        loss = F.binary_cross_entropy_with_logits(logits, orig_preds)
        loss.backward()

        with torch.no_grad():
            grad_sign = x.grad.sign()
            x = x + alpha * grad_sign
            x = torch.max(torch.min(x, orig + eps), orig - eps)
            x = torch.clamp(x, -1.0, 1.0)
            x.requires_grad_(True)

        if (i + 1) % max(1, iters // 5) == 0 or i == iters - 1:
            with torch.no_grad():
                out = model(input_values=x)
                p = torch.sigmoid(out.logits)
                print(f" Iter {i+1}/{iters} - sample probs (first 6):", p.cpu().numpy().squeeze()[:6])

    adv_input = x.detach()

    with torch.no_grad():
        outputs_adv = model(input_values=adv_input)
        logits_adv = outputs_adv.logits
        probs_adv = torch.sigmoid(logits_adv)

    print("\nAdversarial probabilities:")
    print_probs(probs_adv, labels)

    adv_preds = (probs_adv > 0.5).float()
    flips = (adv_preds != orig_preds).float().sum().item()
    total = orig_preds.numel()
    print(f"\nLabel flips: {int(flips)} / {total}")

    # Save adversarial audio
    adv_np = adv_input.cpu().numpy().squeeze()
    adv_tensor = torch.from_numpy(adv_np).unsqueeze(0)
    os.makedirs(args.out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(args.wav_path))[0]
    adv_path = os.path.join(args.out_dir, f"{base}_adv_eps{eps}.wav")
    save_wav_from_tensor(adv_path, adv_tensor, sr=16000)
    print("Saved adversarial WAV to:", adv_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav_path", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="Roblox/voice-safety-classifier")
    parser.add_argument("--eps", type=float, default=0.02, help="max L_inf perturbation (try 0.005..0.05)")
    parser.add_argument("--alpha", type=float, default=0.005, help="PGD step size")
    parser.add_argument("--iters", type=int, default=40)
    parser.add_argument("--out_dir", type=str, default="adv_outputs")
    args = parser.parse_args()
    main(args)
