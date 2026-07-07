"""E118: 多彩种数据混合训练(迁移学习)对 KL8 预测是否有用 — 对照实验.

假设: AutoGluon TimeSeries 的全局模型(DirectTabular/RecursiveTabular 等)跨 item
学习共享动态。若其它彩种(七乐彩/双色球/大乐透/排列3/排列5/七星彩)的 0/1 出现序列
含有可迁移的结构, 混入训练应提升 KL8 的 top-20 命中率; 若各彩种都是独立随机过程,
混入只会稀释训练信号, 命中率不变或下降。

设计(公平对照, 无泄漏):
  A 组: 仅 KL8 的 80 条 0/1 序列
  B 组: KL8 80 条 + qlc 30 条 + ssq红 33 条 + dlt前 35 条 + pl3/pl5/qxc 数字位序列
  两组同模型集合(快速 tabular)、同 time_limit、同随机种子。
  评估: 最近 EVAL_DAYS 个 KL8 开奖日滚动 predict(不重训), 每日取预测均值 top-20,
  与真实 20 号求命中率; 配对 t 检验比较两组差异; 基线 25%。

输出: experiments/e118_multi_lottery/e118_results/transfer_test.md
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

BASE = Path(__file__).parent
DATA_DIR = BASE / "data"
OUT_DIR = BASE / "e118_results"
OUT_DIR.mkdir(exist_ok=True)
ROOT = BASE.parent.parent

EVAL_DAYS = 40
TIME_LIMIT = 240  # 每组训练秒数
SEED = 42

HYPERPARAMS = {
    "DirectTabular": {},
    "RecursiveTabular": {},
}


def kl8_panel() -> pd.DataFrame:
    """KL8 -> 80 条 0/1 序列 (item_id=kl8_XX, timestamp=行号 ns)."""
    df = pd.read_csv(ROOT / "Data" / "kl8_data.csv").sort_values("issue")
    cols = [f"num_{i}" for i in range(1, 21)]
    T = len(df)
    onehot = np.zeros((T, 80), dtype=np.int8)
    for t, (_, r) in enumerate(df.iterrows()):
        for c in cols:
            onehot[t, int(r[c]) - 1] = 1
    frames = []
    ts = pd.to_datetime(np.arange(T), unit="ns")
    for n in range(80):
        frames.append(
            pd.DataFrame(
                {"item_id": f"kl8_{n + 1:02d}", "timestamp": ts, "target": onehot[:, n]}
            )
        )
    return pd.concat(frames, ignore_index=True)


def binary_panel(
    csv: Path, num_cols: list[str], n_max: int, prefix: str
) -> pd.DataFrame:
    """摇球型彩种 -> n_max 条 0/1 序列."""
    df = pd.read_csv(csv).sort_values("date")
    T = len(df)
    onehot = np.zeros((T, n_max), dtype=np.int8)
    for t, (_, r) in enumerate(df.iterrows()):
        for c in num_cols:
            v = int(r[c])
            if 1 <= v <= n_max:
                onehot[t, v - 1] = 1
    frames = []
    ts = pd.to_datetime(np.arange(T), unit="ns")
    for n in range(n_max):
        frames.append(
            pd.DataFrame(
                {
                    "item_id": f"{prefix}_{n + 1:02d}",
                    "timestamp": ts,
                    "target": onehot[:, n],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def digit_panel(csv: Path, num_cols: list[str], prefix: str) -> pd.DataFrame:
    """数字型彩种(0-9) -> 每位一条序列, 归一化到 0/1 尺度 (值/9)."""
    df = pd.read_csv(csv).sort_values("date")
    T = len(df)
    ts = pd.to_datetime(np.arange(T), unit="ns")
    frames = []
    for c in num_cols:
        frames.append(
            pd.DataFrame(
                {
                    "item_id": f"{prefix}_{c}",
                    "timestamp": ts,
                    "target": df[c].values / 9.0,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def other_panels() -> pd.DataFrame:
    parts = [
        binary_panel(
            DATA_DIR / "qlc.csv", [f"num_{i}" for i in range(1, 8)], 30, "qlc"
        ),
        binary_panel(
            ROOT / "Data" / "ssq_data.csv", [f"red_{i}" for i in range(1, 7)], 33, "ssq"
        ),
        binary_panel(
            ROOT / "Data" / "dlt_data.csv",
            [f"front_{i}" for i in range(1, 6)],
            35,
            "dlt",
        ),
        digit_panel(DATA_DIR / "pl3.csv", [f"num_{i}" for i in range(1, 4)], "pl3"),
        digit_panel(DATA_DIR / "pl5.csv", [f"num_{i}" for i in range(1, 6)], "pl5"),
        digit_panel(DATA_DIR / "qxc.csv", [f"num_{i}" for i in range(1, 8)], "qxc"),
    ]
    return pd.concat(parts, ignore_index=True)


def truth_matrix() -> np.ndarray:
    df = pd.read_csv(ROOT / "Data" / "kl8_data.csv").sort_values("issue")
    cols = [f"num_{i}" for i in range(1, 21)]
    T = len(df)
    m = np.zeros((T, 80), dtype=np.int8)
    for t, (_, r) in enumerate(df.iterrows()):
        for c in cols:
            m[t, int(r[c]) - 1] = 1
    return m


def run_group(
    name: str, panel: pd.DataFrame, cutoff: int, truth: np.ndarray
) -> list[float]:
    """训练一次(截止 cutoff), 然后对 cutoff..cutoff+EVAL_DAYS-1 逐日滚动 predict."""
    from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor

    kl8_ids = [f"kl8_{n + 1:02d}" for n in range(80)]
    ts_all = pd.to_datetime(np.arange(cutoff + EVAL_DAYS), unit="ns")

    train_panel = panel[
        ~panel["item_id"].isin(kl8_ids) | (panel["timestamp"] < ts_all[cutoff])
    ]
    # 非 KL8 彩种整条给全(其时间轴独立, 不构成 KL8 泄漏)
    tsdf = TimeSeriesDataFrame.from_data_frame(train_panel)

    predictor = TimeSeriesPredictor(
        target="target",
        prediction_length=1,
        freq="ns",
        eval_metric="MAE",
        path=str(OUT_DIR / f"ag_{name}"),
        verbosity=1,
    )
    predictor.fit(
        tsdf,
        hyperparameters=HYPERPARAMS,
        time_limit=TIME_LIMIT,
        random_seed=SEED,
        enable_ensemble=False,
    )

    kl8_only = panel[panel["item_id"].isin(kl8_ids)]
    rates = []
    for d in range(EVAL_DAYS):
        hist = kl8_only[kl8_only["timestamp"] < ts_all[cutoff + d]]
        ctx = TimeSeriesDataFrame.from_data_frame(hist)
        pred = predictor.predict(ctx)
        mean = pred["mean"].values  # 80 个号码的 next-step 预测
        order = np.argsort(mean)[::-1][:20]
        rates.append(truth[cutoff + d, order].mean())
        print(f"[{name}] day {d + 1}/{EVAL_DAYS} hit {rates[-1]:.2f}")
    return rates


def main() -> None:
    truth = truth_matrix()
    T = truth.shape[0]
    cutoff = T - EVAL_DAYS

    kl8 = kl8_panel()
    panel_a = kl8
    panel_b = pd.concat([kl8, other_panels()], ignore_index=True)
    print(
        f"A 组 items: {panel_a['item_id'].nunique()}, B 组 items: {panel_b['item_id'].nunique()}"
    )

    rates_a = run_group("kl8_only", panel_a, cutoff, truth)
    rates_b = run_group("multi_lottery", panel_b, cutoff, truth)

    a, b = np.array(rates_a), np.array(rates_b)
    t_pair, p_pair = stats.ttest_rel(b, a)
    t_a, p_a = stats.ttest_1samp(a, 0.25)
    t_b, p_b = stats.ttest_1samp(b, 0.25)

    lines = [
        "# E118 多彩种混合训练 (迁移学习) 对照实验\n",
        f"- 设置: 模型 {list(HYPERPARAMS)}, time_limit={TIME_LIMIT}s/组, "
        f"评估最近 {EVAL_DAYS} 个 KL8 开奖日 (滚动 predict, 无重训, 无泄漏), seed={SEED}",
        f"- A 组 (仅 KL8, 80 items): top-20 命中率 = {a.mean():.4%} ± {a.std(ddof=1):.4%} "
        f"(vs 25% 基线: t={t_a:.2f}, p={p_a:.4f})",
        f"- B 组 (KL8+六彩种, {80 + 30 + 33 + 35 + 3 + 5 + 7} items): top-20 命中率 = "
        f"{b.mean():.4%} ± {b.std(ddof=1):.4%} (vs 25%: t={t_b:.2f}, p={p_b:.4f})",
        f"- 配对差异 (B−A): {b.mean() - a.mean():+.4%}, 配对 t={t_pair:.3f}, p={p_pair:.4f}",
        "",
        "### 结论",
    ]
    if p_pair < 0.05 and b.mean() > a.mean():
        lines.append("- ⚠️ 多彩种混合显著提升 — 需进一步复核")
    else:
        lines.append(
            "- ✅ 多彩种数据混合训练**无显著提升** — 各彩种摇奖过程相互独立且各自 i.i.d.,"
            " 没有可迁移的结构; 混入异彩种序列只是给全局模型增加同分布的随机噪声。"
        )
    out = OUT_DIR / "transfer_test.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
