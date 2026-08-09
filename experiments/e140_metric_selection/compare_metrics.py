#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E140: 为 KL8 顺序统计量管线挑选 forecasting metric.

问题: 生产用 eval_metric='WQL'. AutoGluon 1.6 新增 MQL / MAEB / WAPEB / BIAS.
哪个才是这个场景真正该优化的目标?

场景特征 (决定了答案):
  - 20 条序列 = 每期开奖号排序后的第 1..20 位顺序统计量, 取值 1..80
  - 下游消费的是 q0.1..q0.9 整个分位扇面 (拿来拼号池), 不是单点 mean
  - 每个位置在号池里各占 1 个槽位 -> 20 个位置理应等权
  - 各位置尺度差异大: num_1 a_i=3.18, num_10 a_i=8.31, num_20 a_i=3.23

做法: 留出最后 H 期作为预测区间, 构造 6 个候选预测(代表真实的模型失效模式),
用每个 metric 打分, 看哪个 metric 能把"好预测"和"坏预测"分开.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from autogluon.timeseries import TimeSeriesDataFrame
from autogluon.timeseries.metrics import AVAILABLE_METRICS, check_get_evaluation_metric

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "Data" / "kl8_data.csv"

HORIZON = 200
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
TARGET_COLS = [f"num_{i}" for i in range(1, 21)]


def load_panel() -> pd.DataFrame:
    """真实开奖数据 -> 长表, 时间轴用连续序号(修掉跨年期号跳变)."""
    df = pd.read_csv(DATA)
    df["issue"] = pd.to_numeric(df["issue"], errors="coerce")
    df = (
        df.sort_values("issue")
        .drop_duplicates(subset="issue", keep="last")
        .reset_index(drop=True)
    )
    df["_pos"] = np.arange(len(df), dtype="int64")
    long = df.melt(
        id_vars=["_pos"],
        value_vars=TARGET_COLS,
        var_name="item_id",
        value_name="target",
    )
    long["timestamp"] = pd.Timestamp("2000-01-01") + pd.to_timedelta(long["_pos"], "D")
    return long[["item_id", "timestamp", "target"]]


def build_candidates(
    train: pd.DataFrame, index: pd.MultiIndex
) -> dict[str, pd.DataFrame]:
    """构造 6 个候选预测, 每个代表一种真实的模型行为/失效模式."""
    hist = {item: g["target"].to_numpy(float) for item, g in train.groupby("item_id")}

    def flat(per_item_row) -> pd.DataFrame:
        """把每个 item 的一行预测广播到整个预测区间 (i.i.d. 下常数预测就是最优解)."""
        cols = ["mean"] + [str(q) for q in QUANTILES]
        out = pd.DataFrame(index=index, columns=cols, dtype=float)
        for item in hist:
            out.loc[item, :] = per_item_row(item)
        return out

    def climatology(item, shrink=1.0, shift=0.0):
        h = hist[item]
        qs = np.quantile(h, QUANTILES)
        med = np.quantile(h, 0.5)
        qs = med + (qs - med) * shrink + shift
        return np.concatenate([[h.mean() + shift], qs])

    # 等距梯子: E103 里 LSTM/xLSTM 在无信号下坍缩出来的解
    ladder_vals = np.linspace(80 / 21, 80 * 20 / 21, 20)
    ladder = dict(zip(TARGET_COLS, ladder_vals))

    last_draw = {item: hist[item][-1] for item in hist}

    return {
        # 诚实的 i.i.d. 最优解: 每个位置用自己的历史经验分位
        "climatology": flat(lambda it: climatology(it)),
        # 扇面收窄一半 = 过度自信 (分位不校准, 号池会偏窄)
        "overconfident_narrow": flat(lambda it: climatology(it, shrink=0.5)),
        # 扇面放大一倍 = 过于保守
        "underconfident_wide": flat(lambda it: climatology(it, shrink=2.0)),
        # 整体 +3 偏移 = 系统性偏差
        "biased_plus3": flat(lambda it: climatology(it, shift=3.0)),
        # 等距梯子 = 零信息退化解
        "ladder_collapse": flat(
            lambda it: np.concatenate(
                [[ladder[it]], np.full(len(QUANTILES), ladder[it])]
            )
        ),
        # 复读上期 = 统计模型的退化 fallback
        "persistence": flat(
            lambda it: np.concatenate(
                [[last_draw[it]], np.full(len(QUANTILES), last_draw[it])]
            )
        ),
    }


def main() -> int:
    long = load_panel()
    tsdf = TimeSeriesDataFrame.from_data_frame(
        long, id_column="item_id", timestamp_column="timestamp"
    )
    future_index = tsdf.slice_by_timestep(-HORIZON, None).index
    train = long.groupby("item_id", group_keys=False).apply(
        lambda g: g.iloc[:-HORIZON], include_groups=True
    )

    candidates = build_candidates(train, future_index)

    # BIAS 是 evaluate_only (optimum=0, 两侧都算差), 单独处理
    metric_names = [
        "WQL",
        "MQL",
        "SQL",
        "MAE",
        "MAEB",
        "WAPE",
        "WAPEB",
        "MASE",
        "RMSSE",
    ]
    rows = []
    for name, preds in candidates.items():
        pred_tsdf = TimeSeriesDataFrame(preds)
        row = {"candidate": name}
        for m in metric_names:
            scorer = check_get_evaluation_metric(
                m, prediction_length=HORIZON, seasonal_period=1
            )
            # error() = lower is better, 便于直接比大小
            row[m] = scorer.error(tsdf, pred_tsdf)
        bias = check_get_evaluation_metric(
            "BIAS", prediction_length=HORIZON, seasonal_period=1
        )
        row["BIAS"] = bias.score(tsdf, pred_tsdf)
        rows.append(row)

    res = pd.DataFrame(rows).set_index("candidate")
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda v: f"{v:9.4f}")
    print(f"数据: {len(long) // 20} 期, 留出最后 {HORIZON} 期评估, 20 条顺序统计量序列")
    print("\n=== 各 metric 的误差 (越小越好; BIAS 是有符号诊断量, 越接近 0 越好) ===")
    print(res.to_string())

    print("\n=== 排名 (1 = 该 metric 认为最好) ===")
    ranks = res[metric_names].rank()
    print(ranks.astype(int).to_string())

    print("\n=== 关键检验 1: WQL 和 MQL 是不是同一个排序? ===")
    ratio = res["WQL"] / res["MQL"]
    print(f"WQL/MQL 比值: {ratio.to_dict()}")
    print(f"比值离散度 (max/min - 1) = {ratio.max() / ratio.min() - 1:.3e}")
    same = ranks["WQL"].equals(ranks["MQL"])
    print(f"排序完全一致: {same}  -> MQL {'等价于' if same else '不同于'} 现有的 WQL")

    print("\n=== 关键检验 2: 点预测 metric 能否分辨分位扇面的宽窄? ===")
    fan = ["climatology", "overconfident_narrow", "underconfident_wide"]
    for m in ["MAE", "MAEB", "WAPE", "WAPEB"]:
        vals = res.loc[fan, m]
        print(
            f"  {m:6s}: {vals.round(6).to_dict()}  极差={vals.max() - vals.min():.2e}"
        )
    for m in ["WQL", "MQL", "SQL"]:
        vals = res.loc[fan, m]
        print(
            f"  {m:6s}: {vals.round(6).to_dict()}  极差={vals.max() - vals.min():.2e}"
        )

    print("\n=== 关键检验 3: 各位置对 metric 的影响权重 (越均匀越贴合号池用途) ===")
    # 注意: 这里要算的是"位置 i 对整体 metric 的贡献占比", 不是"单独给位置 i 打分".
    # WQL 的分母 Σ|y| 是全局共享的常数, 所以位置 i 的贡献 ∝ 它自己那部分 pinball loss,
    # 与 MQL 的贡献份额完全相同 —— 单独对一个 item 调 WQL.error() 会把共享分母换成
    # 该 item 自己的 Σ|y|, 那测的是别的东西, 不能拿来当权重.
    clim = TimeSeriesDataFrame(candidates["climatology"])
    q_cols = [str(q) for q in QUANTILES]
    ql = np.array(QUANTILES)

    raw_loss, scaled_loss = {}, {}
    for item in TARGET_COLS:
        y = tsdf.loc[item, "target"].to_numpy(float)[-HORIZON:][:, None]
        qp = clim.loc[item, q_cols].to_numpy(float)
        pinball = np.abs((qp - y) * ((y <= qp) - ql)).mean(axis=1)
        raw_loss[item] = pinball.mean()
        # SQL: 再除以该位置自己的历史 lag-1 绝对误差 a_i
        hist = tsdf.loc[item, "target"].to_numpy(float)[:-HORIZON]
        raw_loss[item] = pinball.mean()
        scaled_loss[item] = pinball.mean() / np.abs(np.diff(hist)).mean()

    share = pd.DataFrame(
        {
            "WQL": pd.Series(raw_loss),
            "MQL": pd.Series(raw_loss),
            "SQL": pd.Series(scaled_loss),
        }
    )
    share = share / share.sum()
    print((share * 100).round(2).to_string())
    print("\n各 metric 下 位置权重的 max/min 比 (1.00 = 完全等权):")
    for m in ["WQL", "MQL", "SQL"]:
        print(
            f"  {m}: {share[m].max() / share[m].min():.2f}x"
            f"  (最重 {share[m].idxmax()}, 最轻 {share[m].idxmin()})"
        )

    out = Path(__file__).parent / "metric_comparison.csv"
    res.to_csv(out)
    print(f"\n结果已保存: {out}")
    print(
        f"\n(AutoGluon {__import__('autogluon.timeseries', fromlist=['x']).__version__}, "
        f"可用 metric: {sorted(AVAILABLE_METRICS)})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
