#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KL8 LSTM Multi-Window Predictor (PyTorch)
==========================================

Adapted from Israeli Lottery LSTM approach (Bidirectional LSTM + StandardScaler).
Uses PyTorch (available via NeuralForecast dependency).

Usage:
  python Tools/lstm_predictor.py                    # Latest date
  python Tools/lstm_predictor.py --date 2026-04-11
"""

import os
import sys
import argparse
import warnings
from pathlib import Path
from collections import Counter

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
PRED_BASE = PROJECT_ROOT / "Forecasted" / "kl8"
WINDOWS = [5, 10, 15, 30, 60]
HIDDEN_SIZES = [1024, 512, 256, 128, 64]  # Try largest first, auto-fallback on OOM
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class BiLSTMPredictor(nn.Module):
    def __init__(self, n_features=20, hidden=128, n_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, n_layers,
                            batch_first=True, bidirectional=True, dropout=dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_features),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


def load_kl8_numbers():
    df = pd.read_csv(DATA_FILE)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    target_cols = [f'num_{i}' for i in range(1, 21)]
    nums = df[target_cols].values.astype(float)
    dates = df['date'].dt.strftime('%Y-%m-%d').values
    return nums, dates


def train_and_predict(nums, window_size, hidden=128, epochs=50):
    scaler = StandardScaler()
    scaled = scaler.fit_transform(nums)

    X, y = [], []
    for i in range(len(scaled) - window_size):
        X.append(scaled[i:i + window_size])
        y.append(scaled[i + window_size])
    X = torch.FloatTensor(np.array(X)).to(DEVICE)
    y = torch.FloatTensor(np.array(y)).to(DEVICE)

    if len(X) < 20:
        return None

    model = BiLSTMPredictor(n_features=20, hidden=hidden).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    criterion = nn.MSELoss()

    model.train()
    batch_size = min(64, len(X))
    for epoch in range(epochs):
        indices = torch.randperm(len(X))
        for start in range(0, len(X), batch_size):
            idx = indices[start:start + batch_size]
            optimizer.zero_grad()
            pred = model(X[idx])
            loss = criterion(pred, y[idx])
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        last_window = torch.FloatTensor(scaled[-window_size:]).unsqueeze(0).to(DEVICE)
        pred_scaled = model(last_window).cpu().numpy()

    pred = scaler.inverse_transform(pred_scaled)[0]
    pred_ints = np.clip(np.round(pred), 1, 80).astype(int)
    unique_pred = sorted(set(pred_ints))

    if len(unique_pred) < 20:
        remaining = sorted(set(range(1, 81)) - set(unique_pred))
        pred_sorted = np.sort(pred)
        for pf in pred_sorted:
            if len(unique_pred) >= 20:
                break
            if remaining:
                closest = min(remaining, key=lambda x: abs(x - pf))
                unique_pred.append(closest)
                remaining.remove(closest)
        unique_pred = sorted(set(unique_pred))

    return unique_pred[:20]


def run_predictions(target_date=None):
    print("=" * 60)
    print("  KL8 LSTM Multi-Window Predictor (PyTorch)")
    print("=" * 60)

    nums, dates = load_kl8_numbers()
    print(f"  Data: {len(nums)} draws ({dates[0]} ~ {dates[-1]})")
    print(f"  Device: {DEVICE}")

    if target_date is None:
        pred_dirs = sorted(d.name for d in PRED_BASE.iterdir()
                           if d.is_dir() and d.name.startswith('2')
                           and (d / 'predictions.csv').exists())
        target_date = pred_dirs[-1] if pred_dirs else dates[-1]

    print(f"  Target: {target_date}")
    print(f"  Windows: {WINDOWS}")
    print(f"  Hidden sizes: {HIDDEN_SIZES}")

    # Determine max hidden size that fits in GPU
    viable_hiddens = []
    for h in HIDDEN_SIZES:
        try:
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            test_model = BiLSTMPredictor(n_features=20, hidden=h).to(DEVICE)
            test_x = torch.randn(2, 10, 20).to(DEVICE)
            _ = test_model(test_x)
            del test_model, test_x
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            viable_hiddens.append(h)
            print(f"  ✓ hidden={h} OK")
        except (RuntimeError, torch.cuda.OutOfMemoryError):
            print(f"  ✗ hidden={h} OOM, skip")
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

    if not viable_hiddens:
        viable_hiddens = [64]

    results = {}
    # Best window (w=10) for all hidden sizes
    best_window = 10
    for h in viable_hiddens:
        key = f'h{h}_w{best_window}'
        print(f"\n  Training {key}...", end=' ', flush=True)
        try:
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            pred = train_and_predict(nums, best_window, hidden=h, epochs=40)
            if pred:
                results[key] = pred
                print(f"OK → {pred[:5]}...")
            else:
                print("SKIP")
        except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
            print(f"OOM at h={h}, skip")
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # All windows with default hidden (128)
    for w in WINDOWS:
        key = f'h128_w{w}'
        if key in results:
            continue
        print(f"\n  Training {key}...", end=' ', flush=True)
        try:
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            pred = train_and_predict(nums, w, hidden=128, epochs=40)
            if pred:
                results[key] = pred
                print(f"OK → {pred[:5]}...")
            else:
                print("SKIP")
        except Exception as e:
            print(f"ERROR: {e}")

    if not results:
        print("\n  No predictions!")
        return None

    # Save CSV (wide format)
    out_dir = PRED_BASE / target_date
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for wkey, nums_list in results.items():
        row = {'window': wkey}
        for i, n in enumerate(nums_list):
            row[f'num_{i+1}'] = n
        rows.append(row)
    df_out = pd.DataFrame(rows)
    csv_path = out_dir / "lstm_predictions.csv"
    df_out.to_csv(csv_path, index=False)
    print(f"\n  Saved: {csv_path}")

    # Consensus
    all_preds = Counter()
    for nums_list in results.values():
        for n in nums_list:
            all_preds[n] += 1

    # Save markdown
    md_path = out_dir / "LSTM_PREDICTIONS.md"
    with open(md_path, 'w') as f:
        f.write(f"# KL8 LSTM Multi-Window Predictions — {target_date}\n\n")
        f.write(f"Model: Bidirectional LSTM (PyTorch)\n")
        f.write(f"Hidden sizes: {viable_hiddens} | Windows: {WINDOWS} | Data: {len(nums)} draws\n\n")

        # Wide table
        f.write("| Window |")
        for i in range(1, 21):
            f.write(f" #{i} |")
        f.write("\n|--------|")
        for _ in range(20):
            f.write("-----|")
        f.write("\n")
        for wkey, nums_list in results.items():
            f.write(f"| **{wkey}** |")
            for n in nums_list[:20]:
                f.write(f" {n:2d} |")
            f.write("\n")

        # Consensus
        f.write(f"\n## 多窗口共识\n\n")
        for thresh in [5, 4, 3, 2]:
            consensus = sorted(n for n, c in all_preds.items() if c >= thresh)
            if consensus:
                f.write(f"- **≥{thresh}窗口共识 ({len(consensus)}个)**: "
                        f"{', '.join(f'{n:02d}' for n in consensus)}\n")

        # Frequency table
        f.write(f"\n## 号码频率\n\n")
        f.write("| 号码 | 出现窗口数 |\n|------|----------|\n")
        for n, c in all_preds.most_common(30):
            bar = '█' * c
            f.write(f"| {n:02d} | {c}/{len(results)} {bar} |\n")

        f.write(f"\n> LSTM仅作参考信号, 不保证预测精度。\n")

    print(f"  Saved: {md_path}")

    # Print consensus
    print(f"\n  === 多窗口共识 ===")
    for thresh in [5, 4, 3]:
        consensus = sorted(n for n, c in all_preds.items() if c >= thresh)
        if consensus:
            print(f"  ≥{thresh}窗口: {consensus}")

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", type=str, default=None)
    args = parser.parse_args()
    run_predictions(args.date)
