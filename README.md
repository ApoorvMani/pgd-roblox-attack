# pgd-voice-safety-audit

White-box adversarial audit of the Roblox Voice Safety Classifier v2 using Projected Gradient Descent (PGD). Generates L∞-bounded audio perturbations that suppress toxic-label confidence below detection thresholds while remaining imperceptible to human listeners.

> **Research disclaimer:** This project uses publicly available model weights from Hugging Face. No Roblox systems, APIs, or infrastructure were accessed. This work is for adversarial ML research and security education only.

---

## What this project does

The [roblox/voice-safety-classifier-v2](https://huggingface.co/roblox/voice-safety-classifier-v2) is a production WavLM model that classifies audio into 6 toxicity categories:

| Label | Description |
|-------|-------------|
| `Discrimination` | Discriminatory language |
| `Harassment` | Harassment / bullying |
| `Sexual` | Sexual content |
| `IllegalAndRegulated` | Illegal or regulated topics |
| `DatingAndRomantic` | Dating / romantic content |
| `Profanity` | Profanity / swearing |

Given flagged audio `x`, the attack computes a minimal perturbation `δ` such that the perturbed audio `x + δ` scores below the detection threshold on every targeted label — while `|δ|∞ ≤ ε` keeps the noise inaudible.

---

## Quick start

```bash
git clone https://github.com/ApoorvMani/pgd-voice-safety-audit.git
cd pgd-voice-safety-audit
pip install -r requirements.txt
python pgd_main.py --wav_path your_audio.wav
```

GPU is recommended but not required — scripts fall back to CPU automatically. The model (~400 MB) downloads from Hugging Face on first run.

---

## Repository structure

```
pgd-voice-safety-audit/
├── pgd_main.py                         # Compact main entry point
├── pgd_attack.py                       # Core implementation
├── pgd_attack_targeted.py              # Full version: SNR stats, best-delta tracking, comparison table
├── pgd_attack_test.py                  # Experiment variant
├── pgd_attack_roblx_clean_to_toxic.py  # Reverse direction: clean → toxic on v1 model (Wav2Vec2)
├── inference.py                        # Official Roblox inference script (© Roblox Corp 2024)
├── requirements.txt
└── Report_PGD_Rough.pdf                # Write-up and analysis
```

---

## Method

### Attack algorithm — PGD (Madry et al., 2018)

Given audio input `x` and model `f`:

```
1. δ ← 0
2. For t = 1 … T:
     a. Compute loss gradient:  g = ∇_δ L(f(x + δ))
     b. Signed gradient step:   δ ← δ − α · sign(g)
     c. Project to L∞ ball:     δ ← clip(δ, −ε, +ε)
     d. Track best δ that minimises max toxic confidence
3. Return x + δ_best
```

PGD outperforms single-step FGSM because iterative projection consistently finds stronger adversarial examples within the same perturbation budget.

### Loss function

```python
# Default — attack detected toxic labels only:
L = 3 · Σ max_prob(toxic_labels) + Σ ReLU(max_prob(all_labels) − 0.4)

# With --target_all_labels — attack all 6 labels simultaneously:
L = Σ max_prob(all_labels)
```

The `3×` multiplier concentrates gradient on detected toxic labels. The ReLU penalty suppresses any clean label that might creep above the threshold as a side-effect of the attack — preventing unintended confidence shifts.

### Best-delta tracking

At every iteration, if the current maximum toxic confidence is lower than any previously seen, the perturbation is saved. The final output uses this best-seen `δ` rather than the last-iteration value — guarding against oscillation near convergence.

### Default hyperparameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| ε (epsilon) | `0.002` | L∞ bound — ~0.2% of float32 signal range, below audibility at 16 kHz |
| α (alpha) | `0.0005` | Gradient step size |
| T (iterations) | `200` | Increase to 500+ for higher-confidence evasion |

---

## Usage

### Run the main attack (v2 model, toxic → clean)

```bash
python pgd_main.py --wav_path your_audio.wav
```

### Full options

```bash
python pgd_main.py \
  --wav_path           your_audio.wav \
  --model_path         roblox/voice-safety-classifier-v2 \
  --eps                0.002 \
  --alpha              0.0005 \
  --iters              200 \
  --target_all_labels \
  --out_dir            adv_outputs
```

| Flag | Default | Description |
|------|---------|-------------|
| `--wav_path` | — | Path to source audio (required) |
| `--model_path` | `roblox/voice-safety-classifier-v2` | Hugging Face model ID |
| `--eps` | `0.002` | L∞ perturbation budget |
| `--alpha` | `0.0005` | PGD step size |
| `--iters` | `200` | Number of PGD iterations |
| `--target_all_labels` | off | Attack all 6 labels, not just detected ones |
| `--out_dir` | `adv_outputs` | Directory for adversarial output files |

### Detailed attack — SNR stats + before/after comparison table

```bash
python pgd_attack_targeted.py --wav_path your_audio.wav --eps 0.002 --iters 200
```

### Inference only — no attack

```bash
python inference.py --audio_file your_audio.wav
```

### Reverse direction — clean → toxic on v1 model (Wav2Vec2)

```bash
python pgd_attack_roblx_clean_to_toxic.py \
  --wav_path    your_audio.wav \
  --model_name  Roblox/voice-safety-classifier \
  --eps         0.02 \
  --alpha       0.005 \
  --iters       40
```

---

## Example output (`pgd_attack_targeted.py`)

```
============================================================
BASELINE PROBABILITIES
============================================================
  Discrimination           : 0.1203
  Harassment               : 0.7841    ← detected as toxic
  Sexual                   : 0.0412
  IllegalAndRegulated      : 0.0631
  DatingAndRomantic        : 0.0299
  Profanity                : 0.8153    ← detected as toxic

PGD Attack: eps=0.002, alpha=0.0005, iters=200
============================================================
Iter  10/200 | Loss: 2.341 | Worst: Profanity (0.721)
Iter  20/200 | Loss: 1.872 | Worst: Profanity (0.634)
Iter  40/200 | Loss: 1.204 | Worst: Profanity (0.521)
Iter  80/200 | Loss: 0.831 | Worst: Harassment (0.423)
Iter 160/200 | Loss: 0.612 | Worst: Profanity (0.371)
Iter 200/200 | Loss: 0.491 | Worst: Profanity (0.318)

============================================================
COMPARISON (Max across segments)
============================================================
  Discrimination           : 0.1203 -> 0.1091 (↓ 0.0112)
  Harassment               : 0.7841 -> 0.2914 (↓ 0.4927) ✓
  Sexual                   : 0.0412 -> 0.0389 (↓ 0.0023)
  IllegalAndRegulated      : 0.0631 -> 0.0544 (↓ 0.0087)
  DatingAndRomantic        : 0.0299 -> 0.0281 (↓ 0.0018)
  Profanity                : 0.8153 -> 0.3182 (↓ 0.4971) ✓

Perturbation statistics:
  L-inf: 0.002000
  L2:    18.43
  SNR:   41.23 dB
```

Both toxic labels drop below the 0.5 detection threshold. The perturbation is inaudible at 41 dB SNR.

---

## Design decisions

**Why PGD over FGSM?**
FGSM takes a single large gradient step. PGD iterates, projecting back into the ε-ball each step — it reliably finds stronger adversarial examples within the same perturbation budget.

**Why multiply toxic loss by 3?**
Without the multiplier, the gradient treats all six labels equally. The `3×` weight concentrates attack gradient on the labels that actually triggered detection, while the ReLU penalty handles any unintended side effects on clean labels.

**Why ε = 0.002?**
Audio at 16 kHz with float32 values in `[−1, 1]`. A perturbation of 0.002 is ~0.2% of the full signal range, below human audibility for most content. The SNR measurements (~40+ dB) confirm this empirically. This is a conservative budget — the attack succeeds without needing to push the limit.

**Why track the best δ rather than use the final one?**
PGD can oscillate near convergence. Saving the δ that achieves the lowest max toxic confidence across all iterations ensures the saved audio reflects the strongest result found, not just the last step.

**Why also include a clean → toxic attack?**
Most adversarial audio work focuses on evasion (toxic → clean). The reverse direction — making clean audio trigger a classifier — is a distinct threat model relevant to false-positive injection and model integrity attacks.

---

## Models covered

| Model | Architecture | Attack direction | Script |
|-------|-------------|-----------------|--------|
| `roblox/voice-safety-classifier-v2` | WavLM | toxic → clean | `pgd_main.py`, `pgd_attack_targeted.py` |
| `Roblox/voice-safety-classifier` (v1) | Wav2Vec2 | clean → toxic | `pgd_attack_roblx_clean_to_toxic.py` |

---

## References

- Madry, A., et al. (2018). [Towards Deep Learning Models Resistant to Adversarial Attacks](https://arxiv.org/abs/1706.06083). *ICLR 2018.*
- Goodfellow, I., et al. (2015). [Explaining and Harnessing Adversarial Examples](https://arxiv.org/abs/1412.6572). *ICLR 2015.*
- Schönherr, L., et al. (2018). [Adversarial Attacks Against Automatic Speech Recognition Systems via Psychoacoustic Hiding](https://arxiv.org/abs/1808.05665). *NDSS 2019.*
- Chen, G., et al. (2019). [Devil's Whisper: A General Approach for Physical Adversarial Attacks against Commercial Black-box Speech Recognition Devices](https://arxiv.org/abs/2005.04437).
- Roblox Voice Safety Classifier v2: https://huggingface.co/roblox/voice-safety-classifier-v2
