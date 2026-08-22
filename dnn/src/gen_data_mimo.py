import numpy as np
from scipy.io import savemat
import argparse, os

from channel_model_mimo import kronecker_mimo_channel

QPSK = (1/np.sqrt(2)) * np.array([1+1j, -1+1j, -1-1j, 1-1j])


def _jakes_taps_mimo(H, Ntot, fdTs, N, rng, n_sinusoids=16):
    Lt, n_rx, n_tx = H.shape
    fd_s = fdTs / N
    H_t = np.zeros((Lt, Ntot, n_rx, n_tx), complex)
    for l in range(Lt):
        ht = np.zeros(Ntot, complex)
        for m in range(n_sinusoids):
            th = 2*np.pi*(m+1)/n_sinusoids
            fdm = fd_s*np.cos(th)
            phi = 2*np.pi*rng.random()
            ht += np.exp(1j*(2*np.pi*fdm*np.arange(Ntot)+phi))
        ht /= np.sqrt(n_sinusoids)
        H_t[l] = H[l][None, :, :] * ht[:, None, None]
    return H_t


def gen_dataset_mimo(n_symbols=20000, N=64, M=16, L=5, EbN0_dB=10,
                      n_rx=2, n_tx=2, rho_rx=0.0, rho_tx=0.0,
                      chan_mode='static', fdTs=0.1, seed=0):
    rng = np.random.default_rng(seed)
    P = N + M
    EsN0 = 10**((EbN0_dB + 10*np.log10(2))/10)

    Y = np.zeros((n_symbols, N, n_rx), complex)
    D = np.zeros((n_symbols, N, n_rx, n_tx), complex)
    X = np.zeros((n_symbols, N, n_tx), complex)
    Sigma2 = np.zeros(n_symbols)

    for s in range(n_symbols):
        idx = rng.integers(0, 4, (N, n_tx))
        x = QPSK[idx]

        H = np.stack([
            kronecker_mimo_channel(n_rx, n_tx, rho_rx, rho_tx, rng) / np.sqrt(L+1)
            for _ in range(L+1)
        ], axis=0)

        sig = np.fft.ifft(x, axis=0)
        u = np.concatenate([sig[N-M:N, :], sig], axis=0)

        if chan_mode == 'static':
            rx = np.zeros((P, n_rx), complex)
            for tx in range(n_tx):
                for r in range(n_rx):
                    rx[:, r] += np.convolve(H[:, r, tx], u[:, tx])[:P]
            Dfull = np.zeros((N, n_rx, n_tx), complex)
            for tx in range(n_tx):
                for r in range(n_rx):
                    Dfull[:, r, tx] = np.fft.fft(
                        np.concatenate([H[:, r, tx], np.zeros(N-(L+1))]))
        else:
            Ntot = P
            H_t = _jakes_taps_mimo(H, Ntot, fdTs, N, rng)
            rx = np.zeros((Ntot, n_rx), complex)
            for n in range(Ntot):
                for l in range(L+1):
                    if n-l >= 0:
                        rx[n, :] += H_t[l, n, :, :] @ u[n-l, :]
            rx = rx[:P, :]
            mid = M + N//2
            Dfull = np.zeros((N, n_rx, n_tx), complex)
            for tx in range(n_tx):
                for r in range(n_rx):
                    Dfull[:, r, tx] = np.fft.fft(
                        np.concatenate([H_t[:, mid, r, tx], np.zeros(N-(L+1))]))

        Ps = np.mean(np.abs(rx)**2)
        sigma2 = Ps / EsN0
        rx = rx + np.sqrt(sigma2/2)*(rng.standard_normal((P, n_rx)) +
                                      1j*rng.standard_normal((P, n_rx)))

        y = np.fft.fft(rx[M:, :], axis=0)

        Y[s], D[s], X[s], Sigma2[s] = y, Dfull, x, sigma2

    return {'Y': Y, 'D': D, 'X': X, 'Sigma2': Sigma2,
            'N': N, 'M': M, 'L': L, 'EbN0_dB': EbN0_dB,
            'n_rx': n_rx, 'n_tx': n_tx,
            'rho_rx': rho_rx, 'rho_tx': rho_tx,
            'chan_mode': chan_mode, 'fdTs': fdTs}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=20000)
    ap.add_argument('--mode', default='static', choices=['static', 'jakes'])
    ap.add_argument('--fdTs', type=float, default=0.1)
    ap.add_argument('--EbN0_dB', type=float, default=10.0)
    ap.add_argument('--n_rx', type=int, default=2)
    ap.add_argument('--n_tx', type=int, default=2)
    ap.add_argument('--rho_rx', type=float, default=0.0)
    ap.add_argument('--rho_tx', type=float, default=0.0)
    ap.add_argument('--out', default='data/ofdm_mimo_static.mat')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    ds = gen_dataset_mimo(n_symbols=args.n, chan_mode=args.mode,
                           fdTs=args.fdTs, EbN0_dB=args.EbN0_dB,
                           n_rx=args.n_rx, n_tx=args.n_tx,
                           rho_rx=args.rho_rx, rho_tx=args.rho_tx, seed=args.seed)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    savemat(args.out, ds, do_compression=True)
    print(f"已存 {args.out}: Y {ds['Y'].shape}, D {ds['D'].shape}, X {ds['X'].shape}, "
          f"mode={args.mode}, n_rx={args.n_rx}, n_tx={args.n_tx}")
