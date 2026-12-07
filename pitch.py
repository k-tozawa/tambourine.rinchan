"""
pitch.py
フルートの音程を測るモジュール（YIN、numpy だけで実装。Radxa でも軽く動くように）

参考: A. de Cheveigné and H. Kawahara, "YIN, a fundamental frequency estimator for speech and music" (2002)
"""

import numpy as np


def yin_f0(x, sr, fmin=300.0, fmax=2000.0, threshold=0.15, unvoiced_threshold=0.35):
    """フレーム x の基本周波数(Hz)を返す。音程が無い（雑音・無音）と判断したら nan。

    - threshold: 累積平均正規化差分関数(CMNDF)がこの値を下回る最初の周期を採用する
    - 下回る周期が無いときは最小値の周期を使うが、それも unvoiced_threshold を超えていたら nan
    """
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    # 完全な無音（全部 0 に近い）は、下の計算が崩れて約 2100Hz（音名はド）を返してしまう。前奏の最初のドと
    # 聞き違えて勝手に始まるので、音程なしにする（Snowball の入力音量が 0% に戻ったときや、無音のある WAV で起きる）
    if np.sqrt(np.mean(x * x)) < 1e-6:  # 約 -120dBFS。マイクの雑音はこれよりずっと大きい
        return float("nan")
    n = len(x)
    tau_min = max(1, int(sr / fmax))
    tau_max = min(int(sr / fmin), n // 2)
    w = n - tau_max

    # 差分関数 d(tau) = sum_{j<w} (x[j] - x[j+tau])^2 を、二乗和の累積とFFTの相互相関で計算する
    cs = np.concatenate(([0.0], np.cumsum(x * x)))
    taus = np.arange(tau_max + 1)
    energy_tau = cs[taus + w] - cs[taus]
    fft_n = 1 << int(np.ceil(np.log2(n + w)))
    corr = np.fft.irfft(np.fft.rfft(x, fft_n) * np.fft.rfft(x[:w][::-1], fft_n), fft_n)
    corr = corr[w - 1 : w + tau_max]
    d = cs[w] + energy_tau - 2 * corr
    d[0] = 0.0

    # 累積平均正規化差分関数
    cmnd = np.ones(tau_max + 1)
    running = np.cumsum(d[1:])
    cmnd[1:] = d[1:] * np.arange(1, tau_max + 1) / np.maximum(running, 1e-12)

    below = np.nonzero(cmnd[tau_min:] < threshold)[0]
    if len(below):
        tau = below[0] + tau_min
        while tau + 1 <= tau_max and cmnd[tau + 1] < cmnd[tau]:
            tau += 1
    else:
        tau = int(np.argmin(cmnd[tau_min:])) + tau_min
        if cmnd[tau] > unvoiced_threshold:
            return float("nan")

    # 放物線補間で周期を細かく求める
    shift = 0.0
    if 1 <= tau < tau_max:
        a, b, c = cmnd[tau - 1], cmnd[tau], cmnd[tau + 1]
        denom = a - 2 * b + c
        if denom != 0:
            shift = 0.5 * (a - c) / denom
    return sr / (tau + shift)


def pitch_class(f0, min_midi=60):
    """周波数を音名（ド=0, レ=2, …, シ=11）にする。オクターブのずれは無視する。
    nan や min_midi（ド4）未満は -1（音程なし）。"""
    if f0 is None or not np.isfinite(f0) or f0 <= 0:
        return -1
    midi = 69 + 12 * np.log2(f0 / 440.0)
    if midi < min_midi:
        return -1
    return int(round(midi)) % 12
