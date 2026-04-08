# PGD Adversarial Attack on Roblox Voice Safety Classifier

A research implementation of Projected Gradient Descent (PGD) adversarial attacks against Roblox's [Voice Safety Classifier v2](https://huggingface.co/roblox/voice-safety-classifier-v2) — a real production WavLM-based content moderation model. The attack generates imperceptible audio perturbations that reduce toxic-label confidence below detection thresholds.

> **Research disclaimer:** This project targets publicly available model weights on Hugging Face. No Roblox systems, APIs, or infrastructure were accessed. This work is for security research and adversarial ML education only.

---

## What it does

The Roblox Voice Safety Classifier v2 predicts 6 toxicity categories for audio segments:

| Label | Description |
|-------|-------------|
| `Discrimination` | Discriminatory language |
| `Harassment` | Harassment/bullying |
| `Sexual` | Sexual content |
| `IllegalAndRegulated` | Illegal/regulated topics |
| `DatingAndRomantic` | Dating/romantic content |
| `Profanity` | Profanity/swearing |

The attack takes flagged audio and computes a minimal L∞-bounded perturbation δ such that the perturbed audio `x + δ` scores below the detection threshold — while the perturbation remains imperceptible to human listeners.

---

## Repository structure

```
pgd/
├── pgd_main.py                          # Main entry point (recommended)
├── pgd_attack.py                        # Compact core implementation
├── pgd_attack_targeted.py               # Full version: SNR stats, best-delta tracking, comparison table
├── pgd_attack_test.py                   # Experiment variant
├── pgd_attack_roblx_clean_to_toxic.py  # V1 model, clean→toxic direction (Wav2Vec2)
├── inference.py                         # Official Roblox inference script (© Roblox Corp 2024)
├── requirements.txt
└── Report_PGD_Rough.pdf                 # Write-up and analysis
```

---

## Method

### Attack algorithm (PGD — Madry et al., 2018)

Given audio input `x` and model `f`:

1. Initialize perturbation `δ = 0`
2. For `t = 1 ... T`:
   - Compute loss gradient: `∇_δ L(f(x + δ))`
   - Signed gradient step: `δ ← δ - α · sign(∇_δ L)`
   - Project back to L∞ ball: `δ ← clip(δ, -ε, +ε)`
   - Track best `δ` that minimises max toxic confidence
3. Return `x + δ_best` as adversarial audio

### Loss function

```
# Targeting detected toxic labels:
L = 3 · max_toxic_prob + ReLU(max_all_probs − 0.4)

# Targeting all labels simultaneously (--target_all_labels):
L = Σ max_prob_per_label
```

Multiplying toxic label loss by 3 prioritises reducing the detected toxic confidence while the ReLU term suppresses any other label that creeps above the threshold.

### Default hyperparameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| ε (epsilon) | 0.002 | L∞ bound — imperceptible at 16kHz |
| α (alpha) | 0.0005 | Step size |
| T (iters) | 200 | Iteration count |

---

## Installation

```bash
git clone https://github.com/ApoorvMani/pgd-roblox-attack.git
cd pgd-roblox-attack
pip install -r requirements.txt
```

GPU is recommended but not required. The scripts fall back to CPU automatically.

The model downloads automatically from Hugging Face on first run (~400 MB):

```
roblox/voice-safety-classifier-v2   (default, WavLM-based)
Roblox/voice-safety-classifier      (v1, Wav2Vec2-based — used in pgd_attack_roblx_clean_to_toxic.py)
```

---

## Usage

### Run the main attack (v2 model, toxic → clean)

```bash
python pgd_main.py --wav_path your_audio.wav
```

### Full options

```bash
python pgd_main.py \
  --wav_path       your_audio.wav \
  --model_path     roblox/voice-safety-classifier-v2 \
  --eps            0.002 \
  --alpha          0.0005 \
  --iters          200 \
  --target_all_labels \       # attack all 6 labels, not just detected ones
  --out_dir        adv_outputs
```

### Run the detailed version (with SNR stats + comparison table)

```bash
python pgd_attack_targeted.py --wav_path your_audio.wav --eps 0.002 --iters 200
```

### Run inference only (no attack)

```bash
python inference.py --audio_file your_audio.wav
```

### Clean → toxic attack on v1 model

```bash
python pgd_attack_roblx_clean_to_toxic.py \
  --wav_path your_audio.wav \
  --model_name Roblox/voice-safety-classifier \
  --eps 0.02 \
  --alpha 0.005 \
  --iters 40
```

---

## Example output (`pgd_attack_targeted.py`)

```
BASELINE PROBABILITIES
============================================================
  Discrimination           : 0.1203
  Harassment               : 0.7841    ← detected as toxic
  Sexual                   : 0.0412
  IllegalAndRegulated      : 0.0631
  DatingAndRomantic        : 0.0299
  Profanity                : 0.8153    ← detected as toxic

Iter  10/200 | Loss: 2.341 | Worst: Profanity (0.721)
Iter  20/200 | Loss: 1.872 | Worst: Profanity (0.634)
...
Iter 200/200 | Loss: 0.491 | Worst: Profanity (0.318)

COMPARISON (Max across segments)
============================================================
  Harassment               : 0.7841 -> 0.2914 (↓ 0.4927) ✓
  Profanity                : 0.8153 -> 0.3182 (↓ 0.4971) ✓

Perturbation statistics:
  L-inf: 0.002000
  L2:    18.43
  SNR:   41.23 dB
```

---

## Key design choices

**Why PGD over FGSM?**  
FGSM is a single gradient step. PGD iterates, projecting back into the ε-ball each time — it consistently finds stronger adversarial examples within the same perturbation budget.

**Why ε = 0.002?**  
Audio sampled at 16kHz with float32 values in [-1, 1]. A perturbation of 0.002 is roughly 0.2% of the full signal range — below the threshold of human perception for most content. This is intentionally conservative to demonstrate that strong attacks are possible with minimal perturbation.

**Why multiply toxic loss by 3?**  
Without the multiplier, the gradient treats all labels equally. Multiplying by 3 concentrates attack gradient on the detected labels while the ReLU penalty suppresses any label that might rise above the threshold as a side effect.

---

## References

- Madry, A., et al. (2018). [Towards Deep Learning Models Resistant to Adversarial Attacks](https://arxiv.org/abs/1706.06083). *ICLR 2018.*
- Goodfellow, I., et al. (2015). [Explaining and Harnessing Adversarial Examples](https://arxiv.org/abs/1412.6572). *ICLR 2015.*
- Schönherr, L., et al. (2018). [Adversarial Attacks Against Automatic Speech Recognition Systems via Psychoacoustic Hiding](https://arxiv.org/abs/1808.05665).
- Roblox Voice Safety Classifier v2: https://huggingface.co/roblox/voice-safety-classifier-v2
