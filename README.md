# Low-rank OFDM channel estimation (Track T)

Final project for **Computational Methods and Algorithms**, by Mohammad Rasel.

The project estimates an OFDM channel from noisy pilots, following
O. Edfors, M. Sandell, J.-J. van de Beek, S. K. Wilson and P. O. Börjesson,
"OFDM Channel Estimation by Singular Value Decomposition", *IEEE Transactions on Communications*,
46(7), 931–939, 1998. https://doi.org/10.1109/26.701321

Three estimators are compared:

- **LS** (least squares): trust the pilot measurement as it is, ĥ = z.
- **LMMSE**: ĥ = R(R + σ²I)⁻¹z, which uses how the subcarriers vary together (the covariance R).
- **Rank-r LMMSE**: keep only the r strongest eigen-directions of R and drop the rest.

## What's in this repository

| Folder | Contents |
|---|---|
| `src/` | `ofdm_tools.py`: channel model, estimators, covariance learning, tuning and scoring |
| `experiments/` | one script for each result in the report |
| `results/` | the tables (`.md`) and figures (`.png`) that the experiments save |
| `tests/` | automatic checks of `src/ofdm_tools.py`, run with pytest |
| `playground/` | my step-by-step learning lessons, kept as a record of how I built the project (not needed to reproduce the results) |

## Setup

Open a terminal in the project folder (the folder that contains this README) and use **one** of the two options below.

**Option A: conda**

    conda create -n ofdm python=3.13 -y
    conda activate ofdm
    pip install -r requirements.txt

**Option B: Python's built-in venv (Windows)**

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

On macOS or Linux, activate the venv with `source .venv/bin/activate` instead.

## Run the experiments

Each script prints its table, then saves the table (`.md`) and its figure (`.png`) in `results/`. No windows open.

    python experiments/exp1_snr_sweep.py
    python experiments/exp2_knobs.py
    python experiments/exp3_calibration.py
    python experiments/exp4_mismatch.py
    python experiments/exp5_cost.py

| Script | What it shows | Run time |
|---|---|---|
| `exp1_snr_sweep.py` | LS vs LMMSE vs rank-8 over SNR with the true covariance, compared with theory | a few seconds |
| `exp2_knobs.py` | eigenvalues of R, and NMSE vs rank (the bias–variance trade-off) | a few seconds |
| `exp3_calibration.py` | R learned from S = 8 / 32 / 128 clean or noisy calibration channels; rank truncation vs shrinkage, both tuned on validation data | about 30 s |
| `exp4_mismatch.py` | stress test: the channel changes from 8 to 12 paths; robust design | a few seconds |
| `exp5_cost.py` | setup time vs per-block time for N = 64 to 1024 subcarriers (one CPU core) | about 30 s |

Experiments 1–4 reproduce the numbers in `results/` exactly on any computer, because the random seeds are fixed. The times in Experiment 5 depend on the computer.

## Run the tests

    pytest

This runs the 12 checks in `tests/test_ofdm_tools.py` in a few seconds. Among other things, they check that:

- the true covariance has exactly 8 non-zero eigenvalues, equal to 64 × the path powers;
- LS scores about −SNR, and LMMSE matches its theoretical NMSE;
- rank-8 gives exactly the LMMSE estimate when R is the true covariance;
- a learned covariance is Hermitian with no negative eigenvalues, and approaches the true one with enough data;
- tuning on validation data finds the true number of paths (8).

## Experimental protocol

- **Model** (from the course guide): N = 64 subcarriers, 8 paths at delays ℓ + 0.25 samples with power ∝ exp(−ℓ/2), unit pilots, so z = h + w. SNR = 1/σ².
- **Separate random draws:** calibration seeds 0–19 (S channels each), validation seed 500 (200 channels), test seed 999 (400 channels).
- **Tuning:** the rank (1 to 16) and the shrinkage α (16 values from 0 to 1) are chosen on the validation channels, so both fixes get the same information and the same tuning budget. Ties go to the simpler setting.
- **Uncertainty:** 95% bootstrap ranges that resample whole channels (test channels in Experiments 1 and 4, whole calibration sets in Experiment 3).
- **Simulation privileges (declared):** in the "clean calibration" case, R is learned from the true calibration channels; validation NMSE is computed with the true validation channels. No method ever sees the true test channels.

## Results at a glance (SNR 10 dB unless stated)

- Using the covariance gains about **9 dB** over LS at every SNR (−19.0 vs −9.9 dB). This matches the simple picture: the channel lives in 8 of the 64 directions, and 10·log10(64/8) ≈ 9 dB. Rank-8 is exactly as accurate, because the true R has only 8 non-zero eigenvalues.
- The simulations agree with theory within 0.2 dB (Experiments 1 and 2).
- A covariance learned from noisy calibration needs a fix. With S = 8, shrinkage improves −7.8 to −11.6 dB; with S = 128, rank truncation improves −16.6 to −17.3 dB (Experiment 3).
- When the channel changes, the old covariance hits an error floor near −12.5 dB and becomes worse than LS above about 12 dB SNR. The robust design never breaks, but costs about 3.5–4 dB when the channel has not changed (Experiment 4).
- Per block, the rank-8 work grows like N·r instead of N². Finding the eigenvectors costs more than building the full LMMSE matrix, but it is done only once (Experiment 5).

## How I used AI

I used **Claude** (Anthropic's AI assistant, model Claude Opus 5.5, in the Claude app) as a tutor throughout the project:

- **Learning:** Claude taught me the background step by step, in simple language with small exercises: complex numbers, the OFDM channel model, covariance, LMMSE, eigendecomposition, calibration/validation/test splits and the bootstrap. The `playground/` folder is the record of those lessons.
- **Code:** Claude wrote the code for the lessons and for the final `src/`, `experiments/` and `tests/`. I typed or pasted it, ran every script on my own laptop, compared the outputs with the expected results, tried the suggested changes (noise level, number of calibration and test channels), and committed every step to Git myself.
- **Design:** the model, the methods and the protocol come from the course guide. Claude proposed how to implement them and explained the reasons for each choice.
- **Checking:** Claude compared my results files with its own runs and helped me fix setup problems (Git, Python environments).
- **Report and video:** Claude provided the report's structure, equations and draft text, and helped me plan the video; I also used ChatGPT to help word some sentences. I checked every number against my results and reviewed all of the text.    

Every number in `results/` comes from running this code.

## Scope

Synchronisation, sparse pilots and the paper's full modulation experiments are outside the scope of this project.

## Tested with

Windows, Python 3.14. The exact numpy and matplotlib versions are printed at the top of `results/exp5_cost.md`.