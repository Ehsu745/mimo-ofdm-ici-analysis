"""
sweep_mimo.py

掃描相關性(rho_rx/rho_tx)和都卜勒(fdTs)參數，跑ZF/MMSE，
輸出BER比較表(CSV) + 圖(對應原本SIMO專案 sweep_fdts.py / plot_compare.py 的角色)。
"""
import numpy as np
from scipy.io import savemat
import argparse, os, csv

from gen_data_mimo import gen_dataset_mimo
from detect_mimo import run_detection


def sweep_correlation(n_symbols, n_rx, n_tx, EbN0_dB, rho_list, seed=0):
    """固定EbN0，掃 rho_rx=rho_tx=rho，觀察相關性對BER的影響"""
    rows = []
    for rho in rho_list:
        ds = gen_dataset_mimo(n_symbols=n_symbols, EbN0_dB=EbN0_dB,
                               n_rx=n_rx, n_tx=n_tx,
                               rho_rx=rho, rho_tx=rho,
                               chan_mode='static', seed=seed)
        tmp_path = f'/tmp/_sweep_corr_{rho}.mat'
        savemat(tmp_path, ds)
        results, meta = run_detection(tmp_path, method='all')
        rows.append({'rho': rho, 'zf_ber': results['zf'], 'mmse_ber': results['mmse'],
                     'sic_ber': results['sic']})
        os.remove(tmp_path)
    return rows


def sweep_doppler(n_symbols, n_rx, n_tx, EbN0_dB, fdTs_list, rho_rx=0.0, rho_tx=0.0, seed=0):
    """固定EbN0與相關性，掃 fdTs，觀察都卜勒/ICI對BER的影響"""
    rows = []
    for fdTs in fdTs_list:
        ds = gen_dataset_mimo(n_symbols=n_symbols, EbN0_dB=EbN0_dB,
                               n_rx=n_rx, n_tx=n_tx,
                               rho_rx=rho_rx, rho_tx=rho_tx,
                               chan_mode='jakes', fdTs=fdTs, seed=seed)
        tmp_path = f'/tmp/_sweep_dopp_{fdTs}.mat'
        savemat(tmp_path, ds)
        results, meta = run_detection(tmp_path, method='all')
        rows.append({'fdTs': fdTs, 'zf_ber': results['zf'], 'mmse_ber': results['mmse'],
                     'sic_ber': results['sic']})
        os.remove(tmp_path)
    return rows


def save_csv(rows, path, fieldnames):
    os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def plot_results(corr_rows, dopp_rows, out_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    rho = [r['rho'] for r in corr_rows]
    axes[0].plot(rho, [r['zf_ber'] for r in corr_rows], 'o-', label='ZF')
    axes[0].plot(rho, [r['mmse_ber'] for r in corr_rows], 's-', label='MMSE')
    axes[0].plot(rho, [r['sic_ber'] for r in corr_rows], '^-', label='SIC (MMSE-ordered)')
    axes[0].set_xlabel('Antenna correlation rho (rho_rx = rho_tx)')
    axes[0].set_ylabel('BER')
    axes[0].set_title('Effect of correlation on BER (static)')
    axes[0].set_yscale('log')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    fdTs = [r['fdTs'] for r in dopp_rows]
    axes[1].plot(fdTs, [r['zf_ber'] for r in dopp_rows], 'o-', label='ZF')
    axes[1].plot(fdTs, [r['mmse_ber'] for r in dopp_rows], 's-', label='MMSE')
    axes[1].plot(fdTs, [r['sic_ber'] for r in dopp_rows], '^-', label='SIC (MMSE-ordered)')
    axes[1].set_xlabel('Normalized Doppler fdTs')
    axes[1].set_ylabel('BER')
    axes[1].set_title('Effect of Doppler/ICI on BER (jakes)')
    axes[1].set_yscale('log')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"圖已存: {out_path}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=300, help='每組參數的symbol數')
    ap.add_argument('--n_rx', type=int, default=2)
    ap.add_argument('--n_tx', type=int, default=2)
    ap.add_argument('--ebn0_corr', type=float, default=10.0, help='相關性掃描用的固定EbN0')
    ap.add_argument('--ebn0_dopp', type=float, default=15.0, help='都卜勒掃描用的固定EbN0')
    ap.add_argument('--outdir', default='results')
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    print("=== 掃描相關性 rho ===")
    corr_rows = sweep_correlation(args.n, args.n_rx, args.n_tx, args.ebn0_corr,
                                   rho_list=[0.0, 0.3, 0.6, 0.9])
    for r in corr_rows:
        print(f"  rho={r['rho']:.1f}  ZF={r['zf_ber']:.4f}  MMSE={r['mmse_ber']:.4f}  SIC={r['sic_ber']:.4f}")
    save_csv(corr_rows, os.path.join(args.outdir, 'sweep_correlation.csv'),
              ['rho', 'zf_ber', 'mmse_ber', 'sic_ber'])

    print("\n=== 掃描都卜勒 fdTs ===")
    dopp_rows = sweep_doppler(args.n, args.n_rx, args.n_tx, args.ebn0_dopp,
                               fdTs_list=[0.0, 0.1, 0.2, 0.3, 0.4])
    for r in dopp_rows:
        print(f"  fdTs={r['fdTs']:.1f}  ZF={r['zf_ber']:.4f}  MMSE={r['mmse_ber']:.4f}  SIC={r['sic_ber']:.4f}")
    save_csv(dopp_rows, os.path.join(args.outdir, 'sweep_doppler.csv'),
              ['fdTs', 'zf_ber', 'mmse_ber', 'sic_ber'])

    plot_results(corr_rows, dopp_rows, os.path.join(args.outdir, 'sweep_mimo_results.png'))
