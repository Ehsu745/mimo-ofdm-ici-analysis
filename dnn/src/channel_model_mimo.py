"""
mimo_channel_model.py

從 SIMO 的天線相關性建模(六項修正之一：antenna-correlated noise)延伸到
MIMO 的雙邊相關性(Kronecker model)。
"""

import numpy as np


def exponential_correlation_matrix(n_antennas: int, rho: float) -> np.ndarray:
    if not (0 <= rho < 1):
        raise ValueError("rho 必須在 [0, 1) 範圍內")
    idx = np.arange(n_antennas)
    exponent = np.abs(idx[:, None] - idx[None, :])
    R = rho ** exponent
    return R.astype(complex)


def matrix_sqrt_hermitian(R: np.ndarray) -> np.ndarray:
    eigvals, eigvecs = np.linalg.eigh(R)
    eigvals = np.clip(eigvals, a_min=0, a_max=None)
    return eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.conj().T


def kronecker_mimo_channel(n_rx, n_tx, rho_rx=0.0, rho_tx=0.0, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    R_rx_sqrt = matrix_sqrt_hermitian(exponential_correlation_matrix(n_rx, rho_rx))
    R_tx_sqrt = matrix_sqrt_hermitian(exponential_correlation_matrix(n_tx, rho_tx))
    H_iid = (rng.standard_normal((n_rx, n_tx)) +
             1j * rng.standard_normal((n_rx, n_tx))) / np.sqrt(2)
    return R_rx_sqrt @ H_iid @ R_tx_sqrt
