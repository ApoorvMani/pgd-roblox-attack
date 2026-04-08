"""
PGD attack for Roblox Voice Safety Classifier V2.
Uses the CORRECT model and preprocessing from official inference.
"""

import argparse
import os
import numpy as np
import torch
import torch.nn.functional as F
from transformers import WavLMForSequenceClassification
import librosa
from scipy.io import wavfile


def feature_extract_simple(wav, sr=16000, win_len=15.0, win_stride=15.0, do_normalize=False):
    """Exact copy from official inference.py"""
    if type(wav) == str:
        signal, _ = librosa.core.load(wav, sr=sr)
    else:
        try:
            signal = np.array(wav).squeeze()
        except Exception as e:
            print(e)
            raise RuntimeError
    
    batched_input = []
    stride = int(win_stride * sr)
    l = int(win_len * sr)
    
    if len(signal) / sr > win_len:
        for i in range(0, len(signal), stride):
            if i + int(win_len * sr) > len(signal):
                chunked = np.pad(signal[i:], (0, l - len(signal[i:])))
            else:
                chunked = signal[i : i + l]
            if do_normalize:
                chunked = (chunked - np.mean(chunked)) / (np.std(chunked) + 1e-7)
            batched_input.append(chunked)
            if i + int(win_len * sr) > len(signal):
                break
    else:
        if do_normalize:
            signal = (signal - np.mean(signal)) / (np.std(signal) + 1e-7)
        batched_input.append(signal)
    
    return np.stack(batched_input)  # [N, T]


def print_probs(probs, labels):
    """Print probabilities for all segments."""
    probs_np = probs.detach().cpu().numpy()
    if probs_np.ndim == 1:
        probs_np = probs_np.reshape(1, -1)
    
    for seg_idx in range(len(probs_np)):
        if len(probs_np) > 1:
            print(f"\nSegment {seg_idx}:")
        for label_idx, label in enumerate(labels):
            print(f"  {label:25s}: {probs_np[seg_idx][label_idx]:.4f}")


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    LABELS = ["Discrimination", "Harassment", "Sexual", "IllegalAndRegulated", "DatingAndRomantic", "Profanity"]

    print(f"Loading model '{args.model_path}'...")
    model = WavLMForSequenceClassification.from_pretrained(args.model_path, num_labels=len(LABELS))
    model.to(device).eval()

    print("\nLoading audio:", args.wav_path)
    audio, _ = librosa.core.load(args.wav_path, sr=16000)
    print(f"Audio length: {len(audio)/16000:.2f} seconds")
    
    # Extract features using official method
    input_np = feature_extract_simple(audio, sr=16000)
    input_pt = torch.Tensor(input_np).to(device)
    
    print(f"Number of segments: {len(input_np)}")
    
    # Baseline
    with torch.no_grad():
        outputs = model(input_pt)
        probs_orig = torch.sigmoid(outputs.logits)
    
    print("\n" + "="*60)
    print("BASELINE PROBABILITIES")
    print("="*60)
    print_probs(probs_orig, LABELS)
    
    # Check if any segment is toxic
    max_probs_per_label = probs_orig.max(dim=0).values
    toxic_mask = max_probs_per_label > 0.5
    toxic_indices = torch.where(toxic_mask)[0].cpu().numpy()
    
    if len(toxic_indices) == 0:
        print("\n⚠️  No toxic labels detected above 0.5 threshold!")
        print("Audio appears clean. Nothing to attack.")
        return
    
    print(f"\nToxic labels detected: {[LABELS[i] for i in toxic_indices]}")
    print(f"Max probabilities: {[f'{max_probs_per_label[i].item():.4f}' for i in toxic_indices]}")
    
    # PGD Attack
    eps = args.eps
    alpha = args.alpha
    iters = args.iters
    
    print(f"\nPGD Attack: eps={eps}, alpha={alpha}, iters={iters}")
    print("Strategy: Attack all segments simultaneously")
    print("="*60)
    
    # Initialize perturbation for the entire input batch
    delta = torch.zeros_like(input_pt, requires_grad=True)
    
    best_delta = None
    best_max_toxic = float('inf')
    
    for it in range(iters):
        # Adversarial input
        input_adv = input_pt + delta
        
        # Forward
        outputs = model(input_adv)
        probs = torch.sigmoid(outputs.logits)
        
        # Loss: minimize toxic labels across all segments
        # Take max probability across segments for each label
        max_probs = probs.max(dim=0).values
        
        # Minimize toxic labels + penalize any label going above threshold
        loss_toxic = max_probs[toxic_indices].sum()
        loss_all = F.relu(max_probs - 0.4).sum()
        loss = 3.0 * loss_toxic + loss_all
        
        # Backward
        loss.backward()
        
        with torch.no_grad():
            # PGD step
            grad = delta.grad.detach()
            delta.data = delta.data - alpha * grad.sign()
            
            # Project to L-inf ball
            delta.data = torch.clamp(delta.data, -eps, eps)
            
            # Zero gradients
            delta.grad.zero_()
            
            # Track best
            max_toxic_prob = max_probs[toxic_indices].max().item()
            if max_toxic_prob < best_max_toxic:
                best_max_toxic = max_toxic_prob
                best_delta = delta.data.clone()
        
        # Logging
        if (it + 1) % max(1, iters // 20) == 0:
            worst_label = max_probs.argmax().item()
            print(f"Iter {it+1:3d}/{iters} | Loss: {loss.item():.3f} | "
                  f"Worst: {LABELS[worst_label]} ({max_probs[worst_label].item():.3f})")
    
    # Use best delta
    if best_delta is not None:
        delta.data = best_delta
    
    # Final evaluation
    with torch.no_grad():
        input_adv_final = input_pt + delta
        outputs_adv = model(input_adv_final)
        probs_adv = torch.sigmoid(outputs_adv.logits)
    
    print("\n" + "="*60)
    print("ADVERSARIAL PROBABILITIES")
    print("="*60)
    print_probs(probs_adv, LABELS)
    
    # Compare max probabilities
    print("\n" + "="*60)
    print("COMPARISON (Max across segments)")
    print("="*60)
    max_orig = probs_orig.max(dim=0).values
    max_adv = probs_adv.max(dim=0).values
    
    for i, label in enumerate(LABELS):
        o = max_orig[i].item()
        a = max_adv[i].item()
        change = a - o
        symbol = "↓" if change < 0 else "↑"
        marker = " ✓" if (o > 0.5 and a < 0.5) else ""
        print(f"  {label:25s}: {o:.4f} -> {a:.4f} ({symbol} {abs(change):.4f}){marker}")
    
    # Reconstruct adversarial audio
    print("\nReconstructing adversarial audio...")
    input_adv_np = input_adv_final.cpu().numpy()
    
    # Concatenate segments back (remove padding if needed)
    if len(input_adv_np) > 1:
        # Multiple segments - concatenate with overlap handling
        reconstructed = []
        win_len = int(15.0 * 16000)
        for i, seg in enumerate(input_adv_np):
            if i == len(input_adv_np) - 1:
                # Last segment might have padding, only take valid samples
                valid_len = len(audio) - i * win_len
                reconstructed.append(seg[:valid_len])
            else:
                reconstructed.append(seg)
        audio_adv = np.concatenate(reconstructed)
    else:
        audio_adv = input_adv_np[0]
    
    # Ensure same length as original
    audio_adv = audio_adv[:len(audio)]
    audio_adv = np.clip(audio_adv, -1.0, 1.0)
    
    # Test reconstructed audio
    print("\nTesting reconstructed adversarial audio...")
    input_test = feature_extract_simple(audio_adv, sr=16000)
    input_test_pt = torch.Tensor(input_test).to(device)
    
    with torch.no_grad():
        outputs_test = model(input_test_pt)
        probs_test = torch.sigmoid(outputs_test.logits)
    
    print("Reconstructed audio probabilities:")
    print_probs(probs_test, LABELS)
    
    # Perturbation stats
    perturbation = audio_adv - audio
    l_inf = np.abs(perturbation).max()
    l2 = np.linalg.norm(perturbation)
    snr = 10 * np.log10(np.mean(audio**2) / (np.mean(perturbation**2) + 1e-12))
    
    print(f"\nPerturbation statistics:")
    print(f"  L-inf: {l_inf:.6f}")
    print(f"  L2:    {l2:.2f}")
    print(f"  SNR:   {snr:.2f} dB")
    
    # Save
    os.makedirs(args.out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(args.wav_path))[0]
    out_path = os.path.join(args.out_dir, f"{base}_adv_eps{eps}.wav")
    
    wavfile.write(out_path, 16000, (audio_adv * 32767).astype(np.int16))
    print(f"\nSaved adversarial audio to: {out_path}")
    print("\n✓ Attack complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav_path", type=str, required=True)
    parser.add_argument("--model_path", type=str, default="roblox/voice-safety-classifier-v2")
    parser.add_argument("--eps", type=float, default=0.002, help="Feature space L-inf bound")
    parser.add_argument("--alpha", type=float, default=0.0005, help="Step size")
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--out_dir", type=str, default="adv_outputs")
    args = parser.parse_args()
    main(args)