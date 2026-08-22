# MIMO-OFDM ICI Analysis — MIMO Extension

An extension of [simo-ofdm-ici-analysis](https://github.com/Ehsu745/simo-ofdm-ici-analysis),
generalizing the SIMO-stage channel modeling, ICI analysis, and model-aided
CNN equalizer methodology to a full MIMO (spatial multiplexing) system.

## Background

The original SIMO project evolved through four stages (multi-antenna BER
simulation → six physical-modeling corrections → time-varying channel ICI
analysis → model-aided 1D-CNN equalizer). The Python data pipeline used for
the CNN equalizer (`gen_data.py`) was actually **SISO**, not SIMO (the true
multi-antenna SIMO work lived only in the earlier MATLAB stages). This
project therefore accomplishes two things at once:

1. Extends the CNN equalizer's data pipeline from SISO to SIMO
2. Further extends it to full MIMO (spatial multiplexing across $N_t$
   transmit and $N_r$ receive antennas)

## Architecture

```
channel_model_mimo.py   Kronecker-correlated MIMO channel model (static + Jakes)
gen_data_mimo.py         MIMO data generator (spatial multiplexing, configurable n_rx/n_tx)
detect_mimo.py           ZF / MMSE / SIC (MMSE-ordered V-BLAST) detectors
train_cnn_mimo.py        Multi-task 1D-CNN equalizer (extends the SISO ICI-window design)
sweep_mimo.py            Correlation (rho) / Doppler (fdTs) parameter sweeps
```

**Transmit scheme**: Spatial multiplexing (not STBC) — each tx antenna
carries an independent QPSK stream, preserving continuity with the SISO
stage's "CNN learns the ICI structure" narrative.

## Key Results

### 1. Detector comparison (static channel, correlation sweep, EbN0=10dB, n_rx=n_tx=2)

| rho | ZF | MMSE | SIC |
|---|---|---|---|
| 0.0 | 0.0421 | 0.0409 | 0.0235 |
| 0.9 | 0.2740 | 0.2576 | 0.1886 |

SIC (MMSE-ordered V-BLAST) consistently outperforms MMSE/ZF, with the
advantage growing as antenna correlation increases — confirming the
intended benefit of ordered interference cancellation. The n_rx=n_tx=1
degenerate case correctly converges all three methods to identical values.

### 2. CNN equalizer: core hypothesis holds under MIMO, with an inverted Doppler sensitivity

| Condition | CNN improvement over MMSE |
|---|---|
| n_rx=n_tx=1 (SISO degeneration) | 9.0% |
| 2×2, fdTs=0.2 | 37.2% (after ch=64, separate heads, LR schedule) |
| 2×2, fdTs=0.4 | 23–25% (consistent across EbN0=10/20dB, ruling out the noise operating point) |

**Key finding**: the SISO stage showed CNN's improvement growing with
Doppler; under MIMO the direction **reverses** — higher Doppler shrinks
CNN's relative advantage. A systematic elimination process (window size
W=4→8 had no effect; EbN0=10→20dB had no effect) traced the bottleneck to
fdTs itself, which compounds the joint 16-class spatial-stream
classification with Doppler-induced ICI.

This matches a widely reported limitation of AI-based MIMO detectors in the
literature: **poor generalization across channel statistics**. Most existing
schemes (DetNet, OAMPNet, and other deep-unfolding architectures) are
trained for specific SNR/Doppler conditions, and 3GPP has not yet brought
MIMO detection into its AI/ML standardization scope (by contrast, CSI
feedback compression is already in the Rel-18/19 standardization pipeline).
This project's contribution is reproducing and localizing that bottleneck
in a controlled simulation setting, not claiming to have solved it.

### 3. Bonus finding: a PyTorch MPS backend inference bug

Training on MPS behaved correctly (loss trajectory matched CPU runs), but
the same trained weights produced BER=0.543 (near-random) under MPS
inference versus the correct 0.178 under CPU inference. Fix: keep training
on MPS, move final evaluation explicitly to CPU. This is a known MPS
backend numerical-correctness issue with certain Conv1d/argmax operations
in some PyTorch versions, not a logic error in this project.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy scipy matplotlib torch
```

MPS acceleration is used automatically on Apple Silicon; for Windows/CUDA,
adapt the install commands per the logic in `setup_mimo_env.sh`.

## Reproducing the experiments

```bash
cd dnn/src

# Data generation
python3 gen_data_mimo.py --n 15000 --mode jakes --fdTs 0.2 --EbN0_dB 10 \
    --n_rx 2 --n_tx 2 --out ../../data/ofdm_mimo_jakes.mat

# ZF/MMSE/SIC comparison
python3 detect_mimo.py --mat ../../data/ofdm_mimo_jakes.mat --method all

# Parameter sweep
python3 sweep_mimo.py --n 300 --n_rx 2 --n_tx 2 --outdir ../../results

# CNN equalizer training
python3 train_cnn_mimo.py --data ../../data/ofdm_mimo_jakes.mat \
    --W 4 --epochs 60 --ch 64 --separate_heads --lr_schedule
```

Full development log and per-step validation: [`docs/mimo_progress_report.md`](docs/mimo_progress_report.md).

## Not yet done / future directions

- SDR-based real-world validation (RTL-SDR receiving real OFDM signals,
  comparing simulated vs. measured BER)
- Deep unfolding / model-driven architectures (unrolling iterative detection
  algorithms into learnable network layers, directly targeting the
  cross-condition generalization gap found in this project)
- Bit-level BER has been corrected in `detect_mimo.py`; `train_cnn_mimo.py`
  still uses the original SISO-stage symbol-error definition — reconciling
  the two is still pending
