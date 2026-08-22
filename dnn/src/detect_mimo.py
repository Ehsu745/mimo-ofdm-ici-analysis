"""
detect_mimo.py

讀 gen_data_mimo.py 產出的 .mat，跑 ZF / MMSE / SIC (MMSE-ordered V-BLAST)
三種檢測器，逐子載波做 spatial multiplexing 的 stream separation，算 BER。

Genie-aided: 直接用資料生成時存的真實 Sigma2，不做雜訊估計，
把 ZF/MMSE/SIC 當作演算法比較的 baseline。

BER 採用精確 bit-level 計算 (Gray-coded QPSK)，非symbol-error近似。
"""
import numpy as np
from scipy.io import loadmat
import argparse

QPSK = (1/np.sqrt(2)) * np.array([1+1j, -1+1j, -1-1j, 1-1j])
# Gray coding: 相鄰星座點只差1個bit
#   idx0 (1+1j)  -> 00      idx1 (-1+1j) -> 01
#   idx2 (-1-1j) -> 11      idx3 (1-1j)  -> 10
GRAY_BITS = np.array([[0, 0], [0, 1], [1, 1], [1, 0]])


def qpsk_hard_decision(sym):
    """把任意複數symbol判成最近的QPSK星座點，回傳index (0~3)"""
    dists = np.abs(sym[..., None] - QPSK[None, ...])
    idx = np.argmin(dists, axis=-1)
    return idx


def idx_to_bits(idx):
    """QPSK星座index -> Gray-coded bit pair"""
    return GRAY_BITS[idx]


def zf_detect(Y_k, H_k):
    """
    Y_k : (n_rx,)   單一子載波的接收向量
    H_k : (n_rx, n_tx) 該子載波的通道矩陣
    回傳 x_hat : (n_tx,)
    """
    W = np.linalg.pinv(H_k)          # (n_tx, n_rx)，用pinv比inv穩，處理ill-conditioned情況
    return W @ Y_k


def mmse_detect(Y_k, H_k, sigma2):
    """
    MMSE: x_hat = (H^H H + sigma2 I)^-1 H^H y
    """
    n_tx = H_k.shape[1]
    A = H_k.conj().T @ H_k + sigma2 * np.eye(n_tx)
    W = np.linalg.solve(A, H_k.conj().T)   # (n_tx, n_rx)
    return W @ Y_k


def _mmse_nulling(G, sigma2):
    """MMSE nulling matrix for the (possibly deflated) channel matrix G"""
    k = G.shape[1]
    A = G.conj().T @ G + sigma2 * np.eye(k)
    return np.linalg.solve(A, G.conj().T)


def mmse_sic_detect(Y_k, H_k, sigma2):
    """
    MMSE-ordered SIC (V-BLAST 風格)：
      每一輪挑post-SINR最高(nulling向量norm最小)的串流先解，
      解完後從殘餘訊號減掉該串流貢獻，並從通道矩陣deflate掉該欄，
      重複直到所有 n_tx 條串流都解出來。

    回傳 x_hat : (n_tx,) 按照原始天線順序排列的hard-decision結果
    """
    n_rx, n_tx = H_k.shape
    G = H_k.copy()
    y_res = Y_k.copy()
    remaining = list(range(n_tx))          # 追蹤目前G的欄位對應到原本第幾根tx天線
    x_hat = np.zeros(n_tx, dtype=complex)

    for _ in range(n_tx):
        W = _mmse_nulling(G, sigma2)               # (len(remaining), n_rx)
        norms = np.sum(np.abs(W)**2, axis=1)        # noise amplification，越小代表post-SINR越高
        best_local = np.argmin(norms)
        w_best = W[best_local]
        x_soft = w_best @ y_res
        idx_dec = np.argmin(np.abs(x_soft - QPSK))
        x_dec = QPSK[idx_dec]

        orig_idx = remaining[best_local]
        x_hat[orig_idx] = x_dec

        # 抵消已解出串流的貢獻，deflate通道矩陣
        y_res = y_res - G[:, best_local] * x_dec
        G = np.delete(G, best_local, axis=1)
        remaining.pop(best_local)

    return x_hat


def run_detection(mat_path, method='all'):
    d = loadmat(mat_path)
    Y = d['Y']          # (n_symbols, N, n_rx)
    D = d['D']          # (n_symbols, N, n_rx, n_tx)
    X = d['X']          # (n_symbols, N, n_tx)
    Sigma2 = d['Sigma2'].flatten()  # (n_symbols,)

    n_symbols, N, n_rx = Y.shape
    n_tx = X.shape[2]

    x_true_idx = qpsk_hard_decision(X)   # (n_symbols, N, n_tx)
    x_true_bits = idx_to_bits(x_true_idx)  # (n_symbols, N, n_tx, 2)

    results = {}
    all_methods = ['zf', 'mmse', 'sic']
    methods = all_methods if method == 'all' else [method]

    for m in methods:
        bit_errors = 0
        total_bits = 0
        for s in range(n_symbols):
            sigma2 = Sigma2[s]
            for k in range(N):
                H_k = D[s, k]        # (n_rx, n_tx)
                Y_k = Y[s, k]        # (n_rx,)
                if m == 'zf':
                    x_hat = zf_detect(Y_k, H_k)
                elif m == 'mmse':
                    x_hat = mmse_detect(Y_k, H_k, sigma2)
                else:  # sic
                    x_hat = mmse_sic_detect(Y_k, H_k, sigma2)

                x_hat_idx = qpsk_hard_decision(x_hat)      # (n_tx,)
                hat_bits = idx_to_bits(x_hat_idx)          # (n_tx, 2)
                true_bits = x_true_bits[s, k]              # (n_tx, 2)

                bit_errors += np.sum(hat_bits != true_bits)
                total_bits += n_tx * 2

        ber = bit_errors / total_bits
        results[m] = ber

    return results, {'N': N, 'n_rx': n_rx, 'n_tx': n_tx, 'n_symbols': n_symbols,
                      'EbN0_dB': float(d['EbN0_dB'].flatten()[0]),
                      'chan_mode': str(d['chan_mode'][0]) if 'chan_mode' in d else '?'}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mat', required=True, help='gen_data_mimo.py產出的.mat路徑')
    ap.add_argument('--method', default='all', choices=['zf', 'mmse', 'sic', 'all'])
    args = ap.parse_args()

    results, meta = run_detection(args.mat, args.method)

    print(f"檔案: {args.mat}")
    print(f"設定: N={meta['N']}, n_rx={meta['n_rx']}, n_tx={meta['n_tx']}, "
          f"n_symbols={meta['n_symbols']}, EbN0_dB={meta['EbN0_dB']}, mode={meta['chan_mode']}")
    for m, ber in results.items():
        print(f"  {m.upper():5s} BER = {ber:.4f}")
