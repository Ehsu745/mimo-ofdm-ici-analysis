"""
1D-CNN 等化器 — MIMO 擴展版 (承接 SISO train_cnn.py 的 C 階段架構)

這版加入超參數調整選項，目標是縮小2x2 MIMO下CNN與SISO階段
(47%改善)的差距 —— 目前2x2在60 epochs下約10.4%改善，loss尚未收斂。

新增選項：
  --ch              conv backbone通道寬度 (預設32，跟SISO一致)
  --separate_heads  每條tx串流用獨立FC head (預設關閉，用shared head)
  --lr_schedule     開啟cosine annealing LR scheduler

MPS注意事項：訓練可用MPS加速，但最終evaluation明確移回CPU做
(PyTorch MPS backend在部分版本對Conv1d/argmax有數值正確性問題，
訓練與推論路徑不同，混用MPS推論會得到失真的BER)。
"""
import numpy as np
from scipy.io import loadmat
import torch, torch.nn as nn
import argparse, time

QPSK = (1/np.sqrt(2)) * np.array([1+1j, -1+1j, -1-1j, 1-1j])


def slice_qpsk(z):
    r, i = z.real, z.imag
    o = np.empty_like(z)
    o[(r>0)&(i>0)] = (1+1j)/np.sqrt(2);  o[(r<0)&(i>0)] = (-1+1j)/np.sqrt(2)
    o[(r<0)&(i<0)] = (-1-1j)/np.sqrt(2); o[(r>=0)&(i<0)] = (1-1j)/np.sqrt(2)
    return o


def ber(xhat, x):
    """符號錯誤率 (命名沿用原本SISO腳本慣例，非bit-level BER)"""
    return np.mean(slice_qpsk(xhat) != x)


def zf_eq_mimo(Y, D):
    n_sym, N, n_rx = Y.shape
    n_tx = D.shape[3]
    Df = D.reshape(-1, n_rx, n_tx)
    Yf = Y.reshape(-1, n_rx, 1)
    W = np.linalg.pinv(Df)
    Xhat = np.matmul(W, Yf)[..., 0]
    return Xhat.reshape(n_sym, N, n_tx)


def mmse_eq_mimo(Y, D, EbN0_dB, Sigma2=None):
    n_sym, N, n_rx = Y.shape
    n_tx = D.shape[3]
    Df = D.reshape(-1, n_rx, n_tx)
    Yf = Y.reshape(-1, n_rx, 1)

    if Sigma2 is not None:
        sigma2_flat = np.repeat(Sigma2, N)
    else:
        EsN0 = 10**((EbN0_dB + 10*np.log10(2))/10)
        sigma2_flat = np.full(Df.shape[0], 1.0/EsN0)

    Dh = Df.conj().transpose(0, 2, 1)
    A = np.matmul(Dh, Df) + sigma2_flat[:, None, None] * np.eye(n_tx)[None, :, :]
    B = np.matmul(Dh, Yf)
    Xhat = np.linalg.solve(A, B)[..., 0]
    return Xhat.reshape(n_sym, N, n_tx)


def qpsk_to_class(X):
    r, i = X.real, X.imag
    cls = np.zeros(X.shape, dtype=np.int64)
    cls[(r>0)&(i>0)] = 0; cls[(r<0)&(i>0)] = 1
    cls[(r<0)&(i<0)] = 2; cls[(r>=0)&(i<0)] = 3
    return cls


def class_to_qpsk(cls):
    table = np.array([(1+1j), (-1+1j), (-1-1j), (1-1j)])/np.sqrt(2)
    return table[cls]


def make_windows_mimo(Y, D, W):
    n_sym, N, n_rx = Y.shape
    n_tx = D.shape[3]

    y_t = np.transpose(Y, (0, 2, 1))
    y_feats = np.concatenate([y_t.real, y_t.imag], axis=1)

    d_flat = D.reshape(n_sym, N, n_rx*n_tx)
    d_t = np.transpose(d_flat, (0, 2, 1))
    d_feats = np.concatenate([d_t.real, d_t.imag], axis=1)

    feats = np.concatenate([y_feats, d_feats], axis=1)
    C = feats.shape[1]

    win = 2*W + 1
    out = np.zeros((n_sym, C, N, win), dtype=np.float32)
    for j, off in enumerate(range(-W, W+1)):
        out[:, :, :, j] = np.take(feats, np.arange(N)+off, axis=2, mode='wrap')
    return out.transpose(0, 2, 1, 3).reshape(n_sym*N, C, win), C, n_tx


class CNNEqualizerMIMO(nn.Module):
    """
    Shared conv backbone (跟原本SISO架構相同的3層Conv1d)，
    輸出頭可選 shared (單一FC輸出 n_tx*4 logits reshape) 或
    separate (每條tx串流各自獨立FC head，只共用conv backbone)。
    """
    def __init__(self, win, in_ch, n_tx, ch=32, separate_heads=False):
        super().__init__()
        self.n_tx = n_tx
        self.separate_heads = separate_heads
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, ch, 3, padding=1), nn.ReLU(),
            nn.Conv1d(ch, ch, 3, padding=1), nn.ReLU(),
            nn.Conv1d(ch, ch, 3, padding=1), nn.ReLU(),
        )
        if separate_heads:
            self.heads = nn.ModuleList([
                nn.Sequential(
                    nn.Flatten(),
                    nn.Linear(ch*win, 64), nn.ReLU(),
                    nn.Linear(64, 4)
                ) for _ in range(n_tx)
            ])
        else:
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(ch*win, 64), nn.ReLU(),
                nn.Linear(64, n_tx*4)
            )

    def forward(self, x):
        feat = self.conv(x)
        if self.separate_heads:
            outs = [h(feat) for h in self.heads]
            return torch.stack(outs, dim=1)                    # (batch, n_tx, 4)
        else:
            out = self.head(feat)
            return out.view(-1, self.n_tx, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/ofdm_mimo_jakes.mat')
    ap.add_argument('--W', type=int, default=4, help='單邊鄰近子載波數')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch', type=int, default=4096)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--ch', type=int, default=32, help='conv backbone通道寬度')
    ap.add_argument('--separate_heads', action='store_true')
    ap.add_argument('--lr_schedule', action='store_true', help='開啟cosine annealing LR scheduler')
    args = ap.parse_args()

    m = loadmat(args.data)
    Y, D, X = m['Y'], m['D'], m['X']
    EbN0_dB = float(m['EbN0_dB'].squeeze())
    fdTs = float(m['fdTs'].squeeze()) if 'fdTs' in m else None
    Sigma2 = m['Sigma2'].flatten() if 'Sigma2' in m else None

    n_sym = Y.shape[0]
    n_tr = int(0.8*n_sym)
    Ytr, Yte = Y[:n_tr], Y[n_tr:]
    Dtr, Dte = D[:n_tr], D[n_tr:]
    Xtr, Xte = X[:n_tr], X[n_tr:]
    Sig_tr = Sigma2[:n_tr] if Sigma2 is not None else None
    Sig_te = Sigma2[n_tr:] if Sigma2 is not None else None

    zf_ber   = ber(zf_eq_mimo(Yte, Dte), Xte)
    mmse_ber = ber(mmse_eq_mimo(Yte, Dte, EbN0_dB, Sig_te), Xte)

    dev = 'cuda' if torch.cuda.is_available() else \
          ('mps' if torch.backends.mps.is_available() else 'cpu')

    win = 2*args.W + 1
    Xtr_f, in_ch, n_tx = make_windows_mimo(Ytr, Dtr, args.W)
    Xtr_f = torch.tensor(Xtr_f, device=dev)
    Xtr_l = torch.tensor(qpsk_to_class(Xtr).reshape(-1, n_tx), device=dev)
    Xte_f, _, _ = make_windows_mimo(Yte, Dte, args.W)
    Xte_f = torch.tensor(Xte_f, device=dev)

    model = CNNEqualizerMIMO(win, in_ch, n_tx, ch=args.ch,
                              separate_heads=args.separate_heads).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs) \
        if args.lr_schedule else None
    loss_fn = nn.CrossEntropyLoss()

    n = Xtr_f.shape[0]
    t0 = time.time()
    for ep in range(args.epochs):
        perm = torch.randperm(n, device=dev)
        tot = 0.0
        for i in range(0, n, args.batch):
            bi = perm[i:i+args.batch]
            opt.zero_grad()
            out = model(Xtr_f[bi])
            loss = loss_fn(out.reshape(-1, 4), Xtr_l[bi].reshape(-1))
            loss.backward(); opt.step()
            tot += loss.item()*len(bi)
        if scheduler is not None:
            scheduler.step()
        if ep % 4 == 0 or ep == args.epochs-1:
            cur_lr = opt.param_groups[0]['lr']
            print(f"  epoch {ep:2d}  CE={tot/n:.5f}  lr={cur_lr:.2e}")
    train_t = time.time()-t0

    model.eval()
    # MPS backend在Conv1d/argmax等運算有已知數值正確性問題，訓練用MPS，
    # 推論明確移回CPU避免評估失真
    model_cpu = model.to('cpu')
    Xte_f_cpu = Xte_f.cpu()
    with torch.no_grad():
        pred = model_cpu(Xte_f_cpu).argmax(-1).numpy()

    cnn_ber = ber(class_to_qpsk(pred).reshape(Yte.shape[0], Yte.shape[1], n_tx), Xte)

    print(f"\n===== BER 對比 (MIMO, n_rx={Y.shape[2]}, n_tx={n_tx}, "
          f"fdTs={fdTs}, W={args.W}, ch={args.ch}, "
          f"separate_heads={args.separate_heads}, lr_schedule={args.lr_schedule}) =====")
    print(f"  ZF   : {zf_ber:.4e}")
    print(f"  MMSE : {mmse_ber:.4e}")
    print(f"  CNN  : {cnn_ber:.4e}")
    print(f"  (訓練 {train_t:.1f}s, device={dev})")
    if cnn_ber < mmse_ber*0.95:
        print(f"  ✓ CNN 超越 MMSE ({(1-cnn_ber/mmse_ber)*100:.1f}% 改善)")
    elif cnn_ber <= mmse_ber*1.05:
        print("  ~ CNN 追平 MMSE")
    else:
        print("  ! CNN 尚未追上 MMSE")


if __name__ == '__main__':
    main()
