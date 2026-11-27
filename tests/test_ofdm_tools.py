"""Tests for src/ofdm_tools.py. Run them from the project folder with:  pytest

Each test checks one promise the code must keep: shapes, a maths identity, or a
result that theory predicts. All of them together take a few seconds.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # find the recipe book in src/

import numpy as np
from ofdm_tools import (bootstrap_db, bootstrap_mean, channel_model, learn_table, lmmse_guess,
                        low_rank_guess, make_dataset, nmse_db, robust_table, shrink_table, tune_rank)

NOISE_VAR = 0.1                       # SNR 10 dB


def test_dataset_shapes_and_reproducibility():
    """The same seed gives the same channels; each row is one channel of 64 subcarriers."""
    truth1, obs1, R = make_dataset(seed=1, count=5)
    truth2, obs2, _ = make_dataset(seed=1, count=5)
    assert truth1.shape == obs1.shape == (5, 64)
    assert R.shape == (64, 64)
    assert np.array_equal(truth1, truth2) and np.array_equal(obs1, obs2)
    assert not np.array_equal(truth1, make_dataset(seed=2, count=5)[0])


def test_noise_has_the_requested_power():
    """The noise z - h has average power noise_var on every subcarrier."""
    truth, obs, _ = make_dataset(seed=3, count=2000, noise_var=NOISE_VAR)
    assert abs(np.mean(np.abs(obs - truth) ** 2) / NOISE_VAR - 1) < 0.05


def test_true_covariance_has_exactly_8_nonzero_eigenvalues():
    """R = F diag(p) F^H has 8 non-zero eigenvalues equal to 64 x the path powers; the rest are 0."""
    _, power, R = channel_model()
    values = np.sort(np.linalg.eigvalsh(R))[::-1]
    assert np.allclose(values[:8], 64 * power)
    assert np.all(np.abs(values[8:]) < 1e-9)
    assert np.isclose(np.trace(R).real, 64)          # average power 1 per subcarrier


def test_ls_scores_minus_snr():
    """LS keeps all of the noise, so its NMSE is about -SNR (here -10 dB)."""
    truth, obs, _ = make_dataset(seed=999, count=400, noise_var=NOISE_VAR)
    assert abs(nmse_db(obs, truth) - (-10.0)) < 0.5


def test_lmmse_matches_theory():
    """LMMSE NMSE = sum(lambda s2 / (lambda + s2)) / sum(lambda), to within half a dB."""
    truth, obs, R = make_dataset(seed=999, count=400, noise_var=NOISE_VAR)
    lam = np.clip(np.linalg.eigvalsh(R), 0, None)
    theory = 10 * np.log10(np.sum(lam * NOISE_VAR / (lam + NOISE_VAR)) / np.sum(lam))
    assert abs(nmse_db(lmmse_guess(obs, R, NOISE_VAR), truth) - theory) < 0.5


def test_rank8_equals_lmmse_with_the_true_covariance():
    """With the true R (rank 8), keeping 8 eigen-directions gives exactly the LMMSE estimate."""
    _, obs, R = make_dataset(seed=4, count=50, noise_var=NOISE_VAR)
    assert np.allclose(low_rank_guess(obs, R, NOISE_VAR, rank=8), lmmse_guess(obs, R, NOISE_VAR))


def test_learned_covariance_is_valid():
    """A covariance learned from noisy data is Hermitian with no negative eigenvalues."""
    _, obs, _ = make_dataset(seed=5, count=8, noise_var=NOISE_VAR)
    R_hat = learn_table(obs, NOISE_VAR)
    assert np.allclose(R_hat, R_hat.conj().T)
    assert np.linalg.eigvalsh(R_hat).min() > -1e-9


def test_learned_covariance_approaches_the_truth():
    """With many clean calibration channels, the learned R is close to the true R."""
    truth, _, R = make_dataset(seed=6, count=5000)
    assert np.linalg.norm(learn_table(truth) - R) / np.linalg.norm(R) < 0.05


def test_shrinkage_end_points():
    """alpha = 0 keeps R, alpha = 1 gives (trace(R) / N) I, and every alpha keeps the trace."""
    _, _, R = channel_model()
    assert np.allclose(shrink_table(R, 0.0), R)
    assert np.allclose(shrink_table(R, 1.0), np.trace(R).real / 64 * np.eye(64))
    assert np.isclose(np.trace(shrink_table(R, 0.3)).real, np.trace(R).real)


def test_robust_table_has_unit_power():
    """The uniform-delay covariance is Hermitian with 1 on the diagonal (power 1 per subcarrier)."""
    R = robust_table()
    assert np.allclose(R, R.conj().T)
    assert np.allclose(np.diag(R).real, 1.0)


def test_validation_picks_8_for_the_true_covariance():
    """Tuning the rank on validation channels finds the true number of paths."""
    val_truth, val_obs, R = make_dataset(seed=500, count=200, noise_var=NOISE_VAR)
    assert tune_rank(R, val_obs, val_truth, NOISE_VAR) == 8


def test_bootstrap_ranges_contain_the_estimate():
    """A 95% bootstrap range must contain the score it describes."""
    truth, obs, _ = make_dataset(seed=7, count=100, noise_var=NOISE_VAR)
    low, high = bootstrap_db(obs, truth)
    assert low <= nmse_db(obs, truth) <= high
    values = [1.0, 2.0, 3.0, 4.0]
    low, high = bootstrap_mean(values)
    assert low <= np.mean(values) <= high