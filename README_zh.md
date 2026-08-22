# MIMO-OFDM ICI Analysis — MIMO Extension

本專案為 [simo-ofdm-ici-analysis](https://github.com/Ehsu745/simo-ofdm-ici-analysis) 的延伸，
將SIMO階段的通道建模、ICI分析與model-aided CNN equalizer方法論，
擴展到完整的MIMO (spatial multiplexing) 系統。

## 專案脈絡

原SIMO專案分四階段演進（多接收天線BER模擬 → 六項物理建模修正 →
時變通道ICI分析 → model-aided 1D-CNN equalizer），其中CNN equalizer
所用的Python資料生成pipeline（`gen_data.py`）實際上是**SISO單天線版本**
（MATLAB階段才是真正的SIMO），本專案因此同時完成兩件事：

1. 把CNN equalizer的資料生成pipeline從SISO補到SIMO
2. 再擴展到完整MIMO（$N_t$發射天線 + $N_r$接收天線的spatial multiplexing）

## 系統架構

```
channel_model_mimo.py   Kronecker相關性MIMO通道模型 (靜態 + Jakes時變)
gen_data_mimo.py         MIMO資料生成器 (spatial multiplexing, n_rx/n_tx可調)
detect_mimo.py           ZF / MMSE / SIC (MMSE-ordered V-BLAST) 檢測器
train_cnn_mimo.py        Multi-task 1D-CNN equalizer (承接SISO階段的ICI窗口設計)
sweep_mimo.py            相關性(rho) / 都卜勒(fdTs) 參數掃描
```

**發射策略**：Spatial Multiplexing（非STBC）——每根tx天線獨立QPSK串流，
延續SISO階段CNN equalizer"學習ICI結構"的核心敘事線。

## 關鍵結果

### 1. 檢測演算法比較（static通道，相關性掃描，EbN0=10dB, n_rx=n_tx=2）

| rho | ZF | MMSE | SIC |
|---|---|---|---|
| 0.0 | 0.0421 | 0.0409 | 0.0235 |
| 0.9 | 0.2740 | 0.2576 | 0.1886 |

SIC (MMSE-ordered V-BLAST) 全程優於MMSE/ZF，優勢隨天線相關性升高而擴大，
驗證ordered interference cancellation的設計目的。n_rx=n_tx=1退化案例下
三方法數值完全收斂，正確性確認。

### 2. CNN equalizer：MIMO下核心假說成立，但存在都卜勒敏感度反轉

| 條件 | CNN相對MMSE改善 |
|---|---|
| n_rx=n_tx=1 (SISO退化) | 9.0% |
| 2×2, fdTs=0.2 | 37.2%（ch=64, separate heads, LR schedule後） |
| 2×2, fdTs=0.4 | 23~25%（EbN0=10/20dB下皆同，排除雜訊操作點因素） |

**重要發現**：SISO階段觀察到"CNN改善幅度隨都卜勒增強而擴大"，MIMO下方向
**相反**——都卜勒越高，CNN相對優勢反而縮小。透過系統性排除實驗（窗口大小
W=4→8無效、EbN0=10→20dB無效）定位到瓶頸在於fdTs本身帶來的任務複雜度提升
（16類joint spatial stream分類 + 都卜勒ICI雙重耦合）。

這與文獻中AI-based MIMO檢測器普遍面臨的**跨通道統計特性泛化能力不足**問題
一致——多數現有方案（DetNet、OAMPNet等deep-unfolding架構）都是針對特定
SNR/Doppler條件訓練，3GPP目前也尚未將MIMO detection納入AI/ML標準化範疇
（相對地，CSI回饋壓縮已進入Rel-18/19標準化流程）。本專案的價值在於用
可控的模擬環境重現並定位了這個瓶頸，而非宣稱解決它。

### 3. 意外收穫：PyTorch MPS backend推論bug

訓練用MPS加速正常（loss軌跡與CPU一致），但同一組權重在MPS上推論得到
BER=0.543（接近隨機猜測），CPU推論則正確得到0.178。修復方式：訓練維持
MPS，最終evaluation明確移回CPU。這是PyTorch MPS backend在部分版本對
Conv1d/argmax等運算的已知數值正確性問題，非本專案的邏輯錯誤。

## 環境設置

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy scipy matplotlib torch
```

Apple Silicon會自動啟用MPS加速；Windows/CUDA環境請參考`setup_mimo_env.sh`
的邏輯自行調整安裝指令。

## 重現實驗

```bash
cd dnn/src

# 資料生成
python3 gen_data_mimo.py --n 15000 --mode jakes --fdTs 0.2 --EbN0_dB 10 \
    --n_rx 2 --n_tx 2 --out ../../data/ofdm_mimo_jakes.mat

# ZF/MMSE/SIC檢測比較
python3 detect_mimo.py --mat ../../data/ofdm_mimo_jakes.mat --method all

# 參數掃描
python3 sweep_mimo.py --n 300 --n_rx 2 --n_tx 2 --outdir ../../results

# CNN equalizer訓練
python3 train_cnn_mimo.py --data ../../data/ofdm_mimo_jakes.mat \
    --W 4 --epochs 60 --ch 64 --separate_heads --lr_schedule
```

完整開發過程與逐項驗證記錄見 [`docs/mimo_progress_report.md`](docs/mimo_progress_report.md)。

## 尚未完成 / 未來方向

- SDR實測驗證（RTL-SDR接收真實OFDM訊號，比較模擬與實測BER落差）
- Deep unfolding / model-driven架構（將迭代檢測演算法展開成可學習網路層，
  針對性解決本專案發現的跨通道條件泛化問題）
- bit-level BER已在`detect_mimo.py`修正為精確計算，`train_cnn_mimo.py`
  仍沿用原SISO階段的symbol-error定義，尚待統一
