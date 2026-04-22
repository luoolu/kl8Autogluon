#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KL8 准确率优先选号引擎 v6.15.0 — E54 变长高概率 + E55 xLSTM 接入

v6.15.0: E54 变长高概率号码 + E55 xLSTM 预测器 (2026-04-22)
  =====================================================================
  两项新增研究, Section 11 新增两个独立块:

  E54 — 变长高概率号码选号器:
  - 跨 154 predictor (90 AG + 40 LSTM + 24 xLSTM) 加权共识 + Monte Carlo null
  - 历史命中率 (28 天滚动) 校准权重, cap 2.0, 最低 10 天观察才脱离中性
  - 经验 p-value 三层筛选: Bonferroni(p<0.00013) / strict(p<0.01) / moderate(p<0.05)
  - **变长输出** — 池大小随信号强度变化 (今日 bonferroni=1, strict=5, moderate=15)
  - 每日独立 seed (date-derived SHA256), 避免 walk-forward null 相关性
  - 过滤退化 predictor (size<3) 防止边界裁剪污染
  - 18 天 walk-forward: strict 精度 30.2% CI95 [19%,42%] lift 1.21× (含 1.0, 需 60 天再判)

  E55 — xLSTM 多配置预测器:
  - xLSTM (arXiv 2405.04517) mLSTM-only, 24 config 网格 (4 emb × 6 window)
  - pip install xlstm==2.0.5, CUDA 加速
  - 7 天同网格对比: xLSTM mean_hit 胜 LSTM 于 3/4 matched configs (h512_w60 +1.75)
  - LSTM 13-hit outlier (04-17) 来自 h1024_w5, 扩展 xLSTM w=5/15 后可匹配
  - LSTM max ≠ xLSTM max 于 6/7 天 — 弱相关, 作为互补投票源融入 high_prob_picker

  变更:
  1. 新增 `Tools/xlstm_predictor.py` (24 config) + `Tools/high_prob_picker.py`
  2. `Tools/run_daily.py` step 5 追加 LSTM → xLSTM → high_prob_picker 三步
  3. `Tools/yesterday_hit_report.py` METHODS 加入 `xlstm_predictions`
  4. accuracy_first_engine Section 11 追加 "高概率号码（变长, E54）" 块
  5. `daily_report.json` 新增 `high_prob_pool` 字段
  6. 持久化: `_high_prob_tracker.json` 每日记录 strict/moderate/top20 + 次日命中
  7. 实验: `experiments/e54_high_prob_picker.py` + `experiments/e55_xlstm_vs_lstm.py`

  引擎本身 v6.13.0 → v6.15.0 (跳 v6.14 为 jackpot_combo 预留), 决策机制不变.

v6.13.0: E51 4 项研究完成 + N=9 lift 2.32× 上线 (2026-04-18)
  =====================================================================
  E51 完成 E50 4 项遗留研究, 关键发现:

  A. **Diversification 拉平 E50 阈值优势**: 修复 over-correlation 后,
     q0.6/q0.7/q0.8 阈值差异消失 (全部 lift ≈ 1.05). 默认回退 q0.6_ge8.

  B. **🥇 N=9 calibrated_combo lift 2.32×** (q0.6_ge8/q0.8_ge7 等价):
     - 3750 票 lift 2.325× (CI [0.72, 4.78])
     - vs N=10 的 1.05× — N=9 lift 是 N=10 的 2.2 倍
     - 上线日报作为新策略 ★★★

  C. **q0.5+q0.8 ensemble 失败**: union 与单配置等价; 50/50 split 显著负 (0.41×)

  D. **🚨 月度漂移**: chunk 2 (2025-12 ~ 2026-02 50天) lift 0.39× 显著负
     策略非平稳, 需季度复审 + 风险标注

  变更:
  1. pick_calibrated_combo 默认回退 q0.8_ge7 → q0.6_ge8 (post-fix 等价)
  2. Section 11 新增 "选9 calibrated_combo q0.6_ge8" 块 (lift 2.32× ★★★)
  3. JSON `calibrated_combo_n9` 字段 + `calibrated_combo_25_N9.csv` 导出
  4. 前日验证新增 N=9 cc 行
  5. 警告: 月度漂移风险 + diversification 已修复 + ensemble 失败均记录

v6.12.0: E50 阈值扫描 + 信号融合实验 (2026-04-18)
  =====================================================================
  E50 在 150 天 × 20 (q × ge_threshold) 组合 + 6 信号融合 + 7 dow 上做扫描:
  - q0.8_ge7 / q0.5_ge8 同获 lift 1.18× / tail lift 9.41× — 击败 E49 baseline
  - q0.6_ge8 (E49 baseline) lift 1.08× / tail 7.53×
  - 信号融合 6 变体 全部 < baseline (多分位/dow/wc/overdue/ensemble 都稀释)
  - DOW: Sun 2.36× (1 jackpot 主导), Tue/Wed/Thu/Fri/Sat 显著 < 1

  变更:
  1. `pick_calibrated_combo` 默认阈值 q0.6_ge8 → **q0.8_ge7** (+25% jackpot 命中频率)
  2. 函数参数 cm_quantile / cm_threshold 暴露, 向后兼容可调
  3. 日报标题 + 警告更新到 E50 综合数据
  4. F5 (overdue 融合) 显著负确认: 不要混入非校准信号

v6.11.0: E49 多策略对决 + calibrated_combo 上线 (2026-04-18)
  =====================================================================
  E49 测试 7 种新策略 vs 随机, 发现 calibrated_combo (E48 模板 ∪ CM_q0.6_ge8 信号)
  在 N=10 B=25 获得 **tail lift 7.32×** (3 jackpot 命中 vs 随机期望 0.41, p≈0.008).
  EV lift CI 跨 1.0 不显著 (天花板 71%), 但 jackpot 频率显著提升.

  新增:
  1. `Tools/we_grid_picker.py::pick_calibrated_combo(date, budget=25, N=10)`
  2. Section 11 "选10 calibrated_combo" 块 (与 first 选10/选9 并列), CM 标记 ★
  3. JSON `calibrated_combo` 字段 + `calibrated_combo_25_N10.csv` 导出
  4. 前日验证新增 "Calibrated_combo P=25 选10 ★" 行
  5. 综合警告更新: 显示 7+3 策略对决结论, 强调 EV 不可超越 + tail variance 可优化

  E49 失败策略 (不集成): freq_vote / recency_weighted / intersection / hot_cold_blend /
  conditional_dow / anti_template — lift CI 全部跨 1.0 或显著负, 与 E47 ensemble 同根
  (摧毁多样性 = 摧毁 tail).

v6.10.0: E48 位置模板池接入日报 (2026-04-17)
  =====================================================================
  洞见: 去重 WE 表的格子 (row,col) 位置具有**局部持续性** — 最近 25-50 期中奖
  位置作为模板套用到今日, 回测 60 天尾部 lift 3-6× (对比 E47 ensemble 摧毁尾部).

  新增:
  1. `Tools/we_grid_picker.py::pick_position_templates(date, budget=25, N=10)`
     — 取最近 budget 个有效模板, 套用到今日 WE 读出号码
  2. Section 11 新增 "位置模板池 P=25" 块: 展示最近 10 组 + 25 组并集池
  3. 前日验证新增 "位置模板池 P=25" 行: max hits + 分布 + 是否全中
  4. daily_report.json 新增 `position_templates` 字段供跨日追踪
  5. 警告标注: 60 天内 3× lift 由 1 张 8/9 命中 (¥3000) 主导, 去掉则返奖率 38%
     → 明确为"娱乐策略", 需 150+ 天扩展验证才可升格为稳定策略

v6.9.0: E18 退役 (2026-04-17)
  =====================================================================
  基于用户决策 "明显没用的, 更新记忆, 从日报中删除":
  1. 删除 Section 11 "## 11. 固定格子全中选号 v5.5.0" 的 A/B/C/D/E/F/G/H 八组选3, 4A/4B, 选5, 选6 全部表格
  2. 删除"全中追踪 (A+B+C+D)"累计历史 + "高价值近似 (N中N-1)"近似记录
  3. 删除"K中K全中推荐"对照表 (前期 v6.8.0 加的警告表也同步删除, 只在 5.5b 留单行 retired 记录)
  4. 删除"前日预测验证"中的 A~H / 4A / 4B / E-H / 选4 全中命中行
  5. 停止将 A~H/4A/4B/5/6 写入 _allhit_tracker.json pending, 只留 WE10/P10/S5
  6. 删除 daily_report.json 中 allhit / cross_model_allhit_b/c/d 字段
  7. 删除 daily_report.json 中 cfm_top5/cfm_top10 字段 (v6.8.0 已退役 tiebreaker 但 JSON 仍在写)
  8. Section 11 重命名为 "稳定选号池", 只保留 WE10 / Pool-20→10 / E13 公式 / Top-20 / Dedup+D1 / S5 密度

v6.8.0: 基于 2026-04-17 审计的 3 项修复 (2026-04-17)
  =====================================================================
  1. RETIRED: cross_family (cfm) tiebreaker — 40 天前向 22.7% (声称 30.7%),
     已跌破 25% 随机基线. normalize_rank_scores tiebreaker 切换为
     weighted_scores (WC_q0.6 加权共识, 健康信号 36.2% full/34.5% H2).
     预期: tier_B 24.0% → 26%+, Top-20 低区偏移缓解.
  2. E18 "3中3 A~H=45.3%" 降级 ★★→★ + 警告标注. 23 天前向实测仅 13.0%
     (随机基线 10.6%, p≈0.47). 声称值为 212 天 in-sample 最优分组搜索的
     选择偏差. 表格重写为"声称 vs 实测"对照形式.
  3. NEW Section 5.5b: 历史声称 vs 前向实测 漂移监督表 — 对 5 个关键校准
     信号 + 3 个退役/风险策略自动对比, 漂移 >5pp 标 ⚠, >10pp 标 ✗.

v6.7.0: 信号退化自适应全覆盖 (2026-04-17)
  =====================================================================
  基于 2025-12-17 ~ 2026-04-16 (111天) 全量信号健康审计:
  发现 CQ_RT_ge8 与 WC_q0.6_ge6 出现半段退化 (H1 34.8% → H2 26.3% 等),
  同时 WC_q0.1_ge6/ge7 在最近30天显著上涨 (L30 38-40% vs 全量 24-26%).

  变更:
  1. 扩展自适应降权: CQ_RecursiveTabular_ge8 (+1.5→+0.3) 与
     WC_q0.6_ge7 (+2.0→+0.5) 同样按 60 天 p>0.10 自动降权
  2. WC 系列信号全部纳入 _signal_health_tracker 监控并回填历史 (111天×30键)
  3. MEMORY 更新: 标记 CQ_RT_ge8 趋势退化, WC_q0.1_ge* 为候选信号待60天验证
  4. 移除对 cfm_top5 / cfm_top10 的乐观叙述 (40天实测 22.7%/22.3%, 近基线)
  5. E43/E45/E36 elite 的 30 天单 seed 结论标注 "待再检验"

v6.6.0: 置信等级 + S级校准 (2026-04-05)
  =====================================================================
  1. NEW: 今日置信等级 — CM日=★★(35.5%), WC/CQ日=★(30%), 其他=○(29%)
  2. S级阈值: cal>=8→cal>=6 — 42.9%精度不变, 覆盖更广
  3. 回测数据更新至212天

v6.5.0: E17首日新鲜加权 (2026-04-04)
  =====================================================================
  1. NEW: 首日新鲜加权 — 信号新选中号码×1.3(E17e/f: 29.9% vs 25.9%, +4pp)
     对比昨日calibrated pool, 今日新进入的号码获得30%加成
  2. 报告注解: S/A级号码标注"首日新进"/"连续N天"

v6.4.0: E16信号优化 (2026-04-04)
  =====================================================================
  1. NEW: WC_q0.6_ge7 加权共识信号 — 32.7%(p=0.048*), WF_test=35.0%
     加权模型共识(按MODEL_QUALITY权重), 比CM简单计数更强
  2. S5c: D-2→D-1新鲜度 — D-1=27.95%(p=0.002) > D-2=27.55%, +0.4pp

v6.3.0: 3项关键修复 (2026-04-03)
  =====================================================================
  1. FIX: normalize_rank_scores低区偏移bug — 稀疏校准信号下72个号码
     tied at 0.5, Python stable sort偏低区(85.6%在1-20, 精度22.6%)
     修复: cross_family共识作为tiebreaker, 打破平局
  2. FIX: 禁用AVOID — P10=0(100%天), 排除71/80号码, p=0.17不显著,
     阻塞Delta等正信号
  3. S5c: D-3→D-2新鲜度 — 34.0% hit rate, 0 blank days, +1 hit/day

v6.2.0: E13深度优化 (2026-04-01)
  =====================================================================
  1. 固定格子v2.3: 9/18替换为WF验证top-18 (we_grid_picker.py)
  2. 公式V2减法项确认无效: -(q0.2∩q0.5)和-(q0.4∩q0.5)=0贡献
  3. 最优3分位发现: q0.1+q0.4+q0.8(26.2%, pool=21, CV_std=0.2%)
  4. D-3新鲜度: 3q+D-3=27.7%(p=0.002, pool=9) — Pareto最优
  5. 历史排除法验证: 无效(1901期KS p=0.999, 每期独立)
  6. viewer V3 Section 10: 添加E13研究结论

v6.1.0: 4项运营优化 (2026-03-27)
  =====================================================================
  1. 无条件部署: DEPLOYMENT_MODE="unconditional", pool1_defer恒False
  2. 高置信日标注: 连续命中≥3天标记"高置信日", 用户可自行加仓
  3. CQ_RT_ge9自适应监控: 60天p>0.10自动降权2.8→0.5, 不变异全局
  4. 信号健康仪表板: 集成d3监控到日报, 增量缓存<30秒

v5.7.0: E1信号重校准 — 201天同质数据全量验证 (2026-03-26)
  =====================================================================
  基于201天9模型high_quality同质数据(2025-08-16~2026-03-25)重新校准信号。
  实验: experiments/e1_signal_recalibration.py + e1_deep_analysis.py

  变更:
  1. 移除CM_q0.8_ge3 — p值从0.005退化到0.111, 失去统计显著性
  2. 移除HOT_ge4 — 24.3%低于25%基线, 有害信号
  3. 新增CQ_RecursiveTabular_ge8 — 30.7%(p=0.007**), 167天活跃, 比ge9覆盖更广
  4. OVERDUE_ge8降权 1.1→0.5 — p=0.098, 边缘信号

  A/B测试结果 (Config B vs v5.0.0):
  - Top-5:  29.5%(p=0.001***) vs 27.5%(p=0.036*) — 提升+2.0pp
  - Top-10: 27.8%(p=0.001**) vs 26.5%(p=0.051) — 提升+1.3pp
  - 3-fold CV: 26.9%/28.4%/33.1%, mean=29.5%±2.7% (最低fold>基线)

  校准信号 (201天, 全部p<0.05或边缘有效):
  - CM_q0.6_ge8: 45.3% (p=0.001***, 后半56.0%) — 稀有高精度, 趋势改善中
  - CQ_RecursiveTabular_ge9: 31.4% (p=0.010*, 3-fold稳定) — RT跨9分位
  - CQ_RecursiveTabular_ge8: 30.7% (p=0.007**, 167天) — RT跨8分位, 更广覆盖
  - OVERDUE_ge8: 26.4% (p=0.098, 边缘) — 降权保留

v5.0.0 BREAKING: known_covariates审计 + 信号重校准 (2026-03-21)
  P0审计+修复详见 experiments/nvw1_rebuild/CHANGELOG_v4.md

策略哲学：准确率优先，能找几个是几个
"""

import os
import sys
import json
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from scipy import stats as sp_stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from kl8Forecasting.backtest_window import (
    DEFAULT_BACKTEST_PERIODS,
    describe_backtest_window,
    resolve_backtest_dates,
    resolve_backtest_start_date,
)

DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"
PRIMES = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79}
ENGINE_VERSION = "v6.15.0"
ENGINE_NAME = "Occam Accuracy-First (Pure Calibrated)"
ENGINE_ID = "accuracy_first_v5_0_1_hybrid"

# v6.1.0: 无条件部署策略 — 每天都出号码, 不跳过任何一天
DEPLOYMENT_MODE = "unconditional"
BACKTEST_WINDOW_PERIODS = DEFAULT_BACKTEST_PERIODS
BACKTEST_BASELINE_HIT_RATE = 0.25
BEST_CONSENSUS_QUANTILES = ["0.8", "mean", "0.5"]
TIER_RULES = {
    # v6.6.0: S级cal>=6(审查: cal>=8精度42.9%, 放宽至6扩大覆盖, 精度不变)
    "S": {
        "label": "极高确信",
        "min_calibrated": 6,   # v6.6.0: 8→6 (CM=10, WC+CQ=2+2.8=4.8→不够; CM+any=12→S级)
        "min_confirmations": 2,
        "top_limit": None,
    },
    "A": {
        "label": "高确信",
        "min_calibrated": 2,   # v5.0: 6→2 (CQ_RT_ge9=2.8)
        "min_confirmations": 2,
        "top_limit": 10,
    },
    "B": {
        "label": "中确信",
        "min_calibrated": None,
        "min_confirmations": 1,
        "top_limit": 15,
    },
    "C": {
        "label": "综合Top-20",
        "min_calibrated": None,
        "min_confirmations": None,
        "top_limit": 20,
    },
}

# ============================================================
# 模型质量权重（基于回测个体精度排名）
# ============================================================
MODEL_QUALITY = {
    # v5.0.0: 基于nvw=2+fix leaderboard重新推导 (WQL排序)
    'WeightedEnsemble': 1.3,
    'TemporalFusionTransformer': 1.21,
    'DeepAR': 1.12,
    'Chronos2SmallFineTuned': 1.04,
    'Chronos2': 0.95,
    'DirectTabular': 0.86,
    'ChronosWithRegressor': 0.78,
    'RecursiveTabular': 0.69,
    'SeasonalNaive': 0.6,
}

# ============================================================
# 校准信号权重（v2验证有效，保留并增强）
# ============================================================
CALIBRATED_SIGNALS = {
    # v5.7.0: E1重校准 (201天同质数据, 3-fold CV + A/B测试验证)
    # Top-5: 29.5%(p=0.001***) vs v5.0.0的27.5%(p=0.036*), +2.0pp提升
    'CM_q0.6_ge8': +10.0,   # 45.3% p=0.001*** 后半56.0% — 稀有高精度(43天触发,avg1.2个)
    'WC_q0.6_ge7': +2.0,    # v6.4.0: 32.7% p=0.048* WF=35.0% — 加权共识(E16a验证)
    'CQ_RecursiveTabular_ge9': +2.8,   # 31.4% p=0.010* 3-fold稳定 — RT跨9分位
    'CQ_RecursiveTabular_ge8': +1.5,   # 30.7% p=0.007** 167天活跃 — RT跨8分位(新增)
    # v5.7.0移除: CM_q0.8_ge3 (p=0.111退化), HOT_ge4 (24.3%<基线,有害)
    'OVERDUE_ge8': +0.5,     # 26.4% p=0.098 边缘 — 降权(1.1→0.5)
}


def get_model_weight(model_name):
    """Return the calibrated quality weight for a model name."""
    for key, weight in MODEL_QUALITY.items():
        if key in model_name:
            return weight
    return 1.0


def find_signal_match(signal_key, all_signals):
    """Find a matching signal name with exact match first and CQ fuzzy fallback."""
    if signal_key in all_signals and isinstance(all_signals[signal_key], set):
        return signal_key

    if signal_key.startswith("CQ_"):
        sig_suffix = signal_key.split("_")[-1]
        sig_model = "_".join(signal_key.split("_")[1:-1])
        for key, value in all_signals.items():
            if not key.startswith("CQ_") or not isinstance(value, set):
                continue
            key_suffix = key.split("_")[-1]
            key_model = "_".join(key.split("_")[1:-1])
            if sig_suffix == key_suffix and (sig_model in key_model or key_model in sig_model):
                return key
    return None


def describe_tier_rule(tier_name):
    """Render the public-facing rule text from the shared tier config."""
    rule = TIER_RULES[tier_name]
    parts = []
    if rule["min_calibrated"] is not None:
        parts.append(f"校准分>={rule['min_calibrated']}")
    if rule["min_confirmations"] is not None:
        parts.append(f"{rule['min_confirmations']}+维确认")
    return " 且 ".join(parts) if parts else "综合排序"


def normalize_rank_scores(score_map, tiebreaker=None):
    """Rank-based normalization with tiebreaker for unseen numbers.

    v6.3.0 fix: When calibration signals are sparse (most days only 8-14 numbers
    have nonzero scores), the remaining ~70 numbers all received 0.5, causing
    Python's stable sort to place 1-20 first → severe low-area bias (85.6% of
    Top-20 in zone 1-20, precision 22.6% vs 25% random).

    Fix: use cross_family consensus as tiebreaker for unseen numbers.
    Unseen numbers are scaled to [-0.5, -0.01] so they ALWAYS rank below
    all scored numbers (whose rank range is [0, 1]). This preserves calibration
    signal priority while breaking ties among unseen numbers.
    """
    # Tiebreaker scaling: maps to [lo, hi] range
    def _scale_tiebreaker(tb, lo, hi):
        tb_vals = sorted(tb.values())
        tb_min = tb_vals[0] if tb_vals else 0
        tb_max = tb_vals[-1] if tb_vals else 1
        tb_range = tb_max - tb_min if tb_max > tb_min else 1
        return {n: lo + (hi - lo) * (tb.get(n, 0) - tb_min) / tb_range
                for n in range(1, 81)}

    if not score_map:
        if tiebreaker:
            return _scale_tiebreaker(tiebreaker, 0.25, 0.75)
        return {n: 0.5 for n in range(1, 81)}

    sorted_items = sorted(score_map.items(), key=lambda item: item[1])
    item_count = len(sorted_items)
    if item_count <= 1:
        if tiebreaker:
            result = _scale_tiebreaker(tiebreaker, -0.5, -0.01)
            for num in score_map:
                result[num] = 0.5
            return result
        return {n: 0.5 for n in range(1, 81)}

    rank_scores = {}
    for rank, (num, _) in enumerate(sorted_items):
        rank_scores[num] = rank / (item_count - 1)

    # Unseen numbers: tiebreaker scaled to [-0.5, -0.01]
    # This ensures ALL scored numbers (min rank=0.0) rank above ALL unseen numbers
    if tiebreaker:
        unseen = [n for n in range(1, 81) if n not in rank_scores]
        if unseen:
            tb_vals = [tiebreaker.get(n, 0) for n in unseen]
            tb_min = min(tb_vals)
            tb_max = max(tb_vals)
            tb_range = tb_max - tb_min if tb_max > tb_min else 1
            for n in unseen:
                rank_scores[n] = -0.5 + 0.49 * (tiebreaker.get(n, 0) - tb_min) / tb_range
            return {n: rank_scores.get(n, -0.25) for n in range(1, 81)}

    return {n: rank_scores.get(n, 0.5) for n in range(1, 81)}


def compute_exact_hit_p_value(records):
    """
    Exact upper-tail p-value under the null where each day's selected pool is random.

    Each day follows Hypergeometric(N=80, K=20, n=pool_size). We convolve the daily
    pmfs to obtain the exact distribution of the total hit count across all active days.
    """
    active_records = [record for record in records if record.get("pool", 0) > 0]
    if not active_records:
        return 1.0

    total_hits = sum(record["hits"] for record in active_records)
    distribution = np.array([1.0])
    for record in active_records:
        pool_size = int(record["pool"])
        support = np.arange(0, pool_size + 1)
        pmf = sp_stats.hypergeom.pmf(support, 80, 20, pool_size)
        pmf = pmf / pmf.sum()  # normalize to avoid floating-point drift
        distribution = np.convolve(distribution, pmf)

    return float(np.clip(distribution[int(total_hits):].sum(), 0.0, 1.0))


def summarize_strategy_results(records, eligible_days):
    """Summarize a strategy with both coverage and exact null significance."""
    active_days = len(records)
    pools = [record["pool"] for record in records]
    hits = [record["hits"] for record in records]
    daily_precs = [record["prec"] for record in records]
    total_pool = int(sum(pools))
    total_hits = int(sum(hits))
    selection_precision = total_hits / total_pool if total_pool else 0.0
    avg_pool = float(np.mean(pools)) if pools else 0.0
    avg_hits = float(np.mean(hits)) if hits else 0.0
    avg_daily_precision = float(np.mean(daily_precs)) if daily_precs else 0.0
    expected_hits = total_pool * BACKTEST_BASELINE_HIT_RATE
    lift = (
        (selection_precision - BACKTEST_BASELINE_HIT_RATE) / BACKTEST_BASELINE_HIT_RATE * 100
        if total_pool else 0.0
    )

    return {
        "days": active_days,
        "eligible_days": eligible_days,
        "coverage": active_days / eligible_days if eligible_days else 0.0,
        "avg_pool": avg_pool,
        "avg_hits": avg_hits,
        "avg_daily_precision": avg_daily_precision,
        "selection_precision": selection_precision,
        "total_hits": total_hits,
        "total_pool": total_pool,
        "expected_hits": expected_hits,
        "lift": lift,
        "p_value_exact": compute_exact_hit_p_value(records),
    }


def load_data():
    df = pd.read_csv(DATA_FILE)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    target_cols = [f'num_{i}' for i in range(1, 21)]
    return df, target_cols


def get_actual(df, target_cols, date_str):
    row = df[df['date'] == date_str]
    if len(row) == 0:
        return None
    return set(int(row.iloc[0][c]) for c in target_cols)


def load_predictions_raw(date_str):
    """加载predictions保留完整位置和分位信息"""
    pf = PRED_DIR / date_str / "predictions.csv"
    if not pf.exists():
        return None
    preds = pd.read_csv(pf)
    result = {}
    for _, row in preds.iterrows():
        model = row['model']
        q = str(row['quantile'])
        positions = []
        for i in range(1, 21):
            v = row[f'number_{i}']
            if pd.notna(v):
                positions.append(int(round(max(1, min(80, v)))))
            else:
                positions.append(None)
        nums = set(v for v in positions if v is not None and 1 <= v <= 80)
        if model not in result:
            result[model] = {}
        result[model][q] = {'positions': positions, 'set': nums}
    return result


# ============================================================
# 信号计算层
# ============================================================

def compute_cross_model_signals(pred_raw):
    """
    跨模型交集：同一分位数下，≥N个模型都预测的号码
    增强：使用模型质量加权投票
    """
    signals = {}
    weighted_signals = {}
    quantiles = set()
    for m in pred_raw:
        quantiles.update(pred_raw[m].keys())

    for q in sorted(quantiles):
        num_counter = Counter()
        weighted_counter = defaultdict(float)
        n_models = 0
        for m in pred_raw:
            if q in pred_raw[m]:
                weight = get_model_weight(m)
                for n in pred_raw[m][q]['set']:
                    num_counter[n] += 1
                    weighted_counter[n] += weight
                n_models += 1

        for threshold in range(3, n_models + 1):
            key = f"CM_q{q}_ge{threshold}"
            signals[key] = {n for n, c in num_counter.items() if c >= threshold}

        # 加权共识: 高质量模型投票权重更大
        weighted_signals[q] = weighted_counter

    return signals, weighted_signals


def compute_cross_quantile_signals(pred_raw):
    """跨分位数交集：同一模型下，≥N个分位数都预测的号码"""
    signals = {}
    for model in pred_raw:
        num_counter = Counter()
        n_q = len(pred_raw[model])
        for q, data in pred_raw[model].items():
            for n in data['set']:
                num_counter[n] += 1

        for threshold in range(5, n_q + 1):
            key = f"CQ_{model}_ge{threshold}"
            signals[key] = {n for n, c in num_counter.items() if c >= threshold}

    return signals


def compute_convergence_signals(pred_raw):
    """
    [v4.1.3延续] 分位收敛度分析：
    对每个模型每个位置(1-20)，从9个分位值计算IQR
    IQR小 = 模型对该位置预测值高度确信
    → 提取IQR最小位置的中位数值作为高确信号码

    注意：这里的IQR是对同一位置跨不同分位数的预测值的离散度，
    衡量的是模型对该位置预测的不确定性。
    """
    convergent_nums = Counter()  # {number: convergence_score}

    for model, q_data in pred_raw.items():
        weight = get_model_weight(model)

        numeric_qs = {}
        for q_str, data in q_data.items():
            if q_str == 'mean':
                continue
            try:
                numeric_qs[float(q_str)] = data['positions']
            except ValueError:
                continue

        if len(numeric_qs) < 5:
            continue

        sorted_q = sorted(numeric_qs.keys())

        for pos in range(20):
            vals = []
            for q_level in sorted_q:
                v = numeric_qs[q_level][pos]
                if v is not None and 1 <= v <= 80:
                    vals.append(v)

            if len(vals) >= 5:
                q25 = np.percentile(vals, 25)
                q75 = np.percentile(vals, 75)
                iqr = q75 - q25
                median_val = int(round(np.median(vals)))

                if 1 <= median_val <= 80:
                    # IQR <= 3: 非常收敛; <= 5: 中等; > 5: 分散
                    if iqr <= 3:
                        convergent_nums[median_val] += weight * 2.0
                    elif iqr <= 5:
                        convergent_nums[median_val] += weight * 1.0

    return convergent_nums


def compute_enhanced_stat_signals(df, target_cols, target_date):
    """
    增强统计信号：充分利用所有统计特征

    参数 df: 已截断的 train_df (date < target_date), 由调用方保证
    返回: scores, details, raw_features
    """
    train_df = df  # 调用方已传入截断的train_df, 无需再次过滤
    if len(train_df) < 50:
        return {n: 0.0 for n in range(1, 81)}, {}, {}

    base_rate = 20.0 / 80.0
    scores = defaultdict(float)
    details = defaultdict(list)
    raw = {}

    # ---- 1. 遗漏分析（精确到期） ----
    last_seen = {}
    for idx, (_, row) in enumerate(train_df.iterrows()):
        for c in target_cols:
            last_seen[int(row[c])] = idx
    total_rows = len(train_df)

    overdue = {}
    for n in range(1, 81):
        gap = total_rows - 1 - last_seen.get(n, -1)  # -1 for never-seen numbers
        overdue[n] = gap
        # 遗漏越久，回补信号越强（经验校准）
        # v4.7.0注: gap全桶24.6-25.3%(p=0.60)独立无预测力,
        # 但消融实验-0.37%表明通过分区均衡间接生效, 保留原权重
        if gap >= 12:
            scores[n] += 4.0
            details[n].append(f'OD{gap}')
        elif gap >= 8:
            scores[n] += 2.5
            details[n].append(f'OD{gap}')
        elif gap >= 5:
            scores[n] += 1.0
        elif gap <= 1:
            scores[n] -= 0.5  # gap=1=基线25.10%, 惩罚保留因消融结果
    raw['overdue'] = overdue

    # ---- 2. 多周期频率偏差分析 ----
    recent_windows = [5, 10, 30, 100]
    freq_analysis = {}
    for window in recent_windows:
        recent = train_df.tail(window)
        counter = Counter()
        for _, row in recent.iterrows():
            for c in target_cols:
                counter[int(row[c])] += 1
        freq_analysis[window] = counter

    for n in range(1, 81):
        # 短期 vs 长期偏差
        actual_100 = min(100, len(train_df))
        rate_5 = freq_analysis[5].get(n, 0) / min(5, len(train_df))
        rate_10 = freq_analysis[10].get(n, 0) / min(10, len(train_df))
        rate_30 = freq_analysis[30].get(n, 0) / min(30, len(train_df))
        rate_100 = freq_analysis[100].get(n, 0) / actual_100

        # 短期过热(5期>=3次) → 均值回归，减分
        if rate_5 >= 0.6:
            scores[n] -= 2.0
            details[n].append('HOT5')
        # 短期极冷(10期未出) → 回补可能
        if freq_analysis[10].get(n, 0) == 0:
            scores[n] += 1.5
            details[n].append('COLD10')
        # 中长期偏差：30期显著低于100期均值
        if rate_100 > base_rate * 0.8:  # 长期正常
            if rate_30 < rate_100 * 0.7:
                scores[n] += 1.0
                details[n].append('MR30')  # 均值回归
    raw['freq'] = freq_analysis

    # ---- 3. 分区均衡约束（强化） ----
    recent_30 = train_df.tail(30)
    zone_means = [0, 0, 0, 0]
    zone_stds = [[], [], [], []]
    for _, row in recent_30.iterrows():
        nums = sorted([int(row[c]) for c in target_cols])
        z_counts = [0, 0, 0, 0]
        for num in nums:
            z_counts[(num - 1) // 20] += 1
        for z in range(4):
            zone_stds[z].append(z_counts[z])
            zone_means[z] += z_counts[z]
    zone_means = [z / 30 for z in zone_means]
    zone_stds = [np.std(z) for z in zone_stds]

    last_draw = sorted([int(train_df.iloc[-1][c]) for c in target_cols])
    zone_last = [0, 0, 0, 0]
    for num in last_draw:
        zone_last[(num - 1) // 20] += 1

    for n in range(1, 81):
        z = (n - 1) // 20
        deficit = zone_means[z] - zone_last[z]
        # 使用标准差归一化
        if zone_stds[z] > 0:
            z_score = deficit / zone_stds[z]
        else:
            z_score = deficit
        # deficit > 1σ: 强补涨信号
        if z_score > 1.0:
            scores[n] += z_score * 2.0
            details[n].append(f'Z{z+1}+{z_score:.1f}σ')
        elif z_score < -1.0:
            scores[n] += z_score * 1.5  # 过剩减分（z_score是负数）
            details[n].append(f'Z{z+1}{z_score:.1f}σ')
        elif abs(deficit) >= 0.5:
            scores[n] += deficit * 1.5
    raw['zone_means'] = zone_means
    raw['zone_last'] = zone_last
    raw['last_draw'] = last_draw

    # ---- 4. 奇偶/质合均值回归 ----
    # v4.4.0: 消融实验证明odd_even信号有害(移除后精度+0.23%), 仅保留raw数据用于报告
    odd_counts = []
    for _, row in recent_30.iterrows():
        nums = [int(row[c]) for c in target_cols]
        odd_counts.append(sum(1 for x in nums if x % 2 == 1))
    mean_odd = np.mean(odd_counts)
    last_odd = sum(1 for x in last_draw if x % 2 == 1)
    # 不再影响scores, 仅保留raw用于统计画像
    raw['mean_odd'] = mean_odd
    raw['last_odd'] = last_odd

    # ---- 5. 和值约束 ----
    recent_sums = []
    for _, row in recent_30.iterrows():
        nums = [int(row[c]) for c in target_cols]
        recent_sums.append(sum(nums))
    sum_mean = np.mean(recent_sums)
    sum_std = np.std(recent_sums)
    last_sum = sum(last_draw)
    sum_z = (last_sum - sum_mean) / sum_std if sum_std > 0 else 0

    for n in range(1, 81):
        if sum_z > 1.0:  # 偏高→预期下期回落→小号加分
            bonus = max(0, (50 - n) / 80) * sum_z * 1.5
            scores[n] += bonus
        elif sum_z < -1.0:  # 偏低→大号加分
            bonus = max(0, (n - 30) / 80) * abs(sum_z) * 1.5
            scores[n] += bonus
    raw['sum_mean'] = sum_mean
    raw['last_sum'] = last_sum
    raw['sum_z'] = sum_z

    # ---- 6. 尾号均衡 ----
    tail_means = {t: 0 for t in range(10)}
    for _, row in recent_30.iterrows():
        for c in target_cols:
            tail_means[int(row[c]) % 10] += 1
    tail_means = {t: v / 30 for t, v in tail_means.items()}
    tail_last = Counter(n % 10 for n in last_draw)

    for n in range(1, 81):
        t = n % 10
        deficit = tail_means[t] - tail_last.get(t, 0)
        if abs(deficit) >= 0.5:
            scores[n] += deficit * 1.2
            if deficit > 0.5:
                details[n].append(f't{t}+')
    raw['tail_means'] = tail_means

    # ---- 7. 星期几条件概率 ----
    # v4.4.0: 消融实验证明DOW信号零贡献(+0.03%), 移除评分影响, 仅保留raw
    dow = pd.Timestamp(target_date).dayofweek
    same_dow = train_df[train_df['date'].dt.dayofweek == dow]
    dow_freq = Counter()
    for _, row in same_dow.iterrows():
        for c in target_cols:
            dow_freq[int(row[c])] += 1
    raw['dow_freq'] = dow_freq

    # ---- 8. 连号对趋势 ----
    pair_counter = Counter()
    for _, row in recent_30.iterrows():
        nums = sorted([int(row[c]) for c in target_cols])
        for i in range(len(nums) - 1):
            if nums[i + 1] - nums[i] == 1:
                pair_counter[(nums[i], nums[i + 1])] += 1

    for (a, b), cnt in pair_counter.items():
        if cnt >= 5:
            scores[a] += 1.5
            details[a].append(f'CP{a}-{b}')
            scores[b] += 1.5
            details[b].append(f'CP{a}-{b}')
    raw['consec_pairs'] = pair_counter

    # ---- 9. 跨期跟随分析 ----
    # [BUG FIX v4.1] 修复数据泄露: range上限-2避免使用最后一行的下一期
    if len(train_df) >= 2:
        follow_probs = Counter()
        for i in range(max(0, len(train_df) - 100), len(train_df) - 1):
            curr = set(int(train_df.iloc[i][c]) for c in target_cols)
            nxt = set(int(train_df.iloc[i + 1][c]) for c in target_cols)
            for n in curr:
                if n in nxt:
                    follow_probs[n] += 1

        for n in range(1, 81):
            if n in set(last_draw):
                follow_rate = follow_probs.get(n, 0) / max(1, freq_analysis[100].get(n, 1))
                if follow_rate > 0.35:
                    scores[n] += 1.0
                    details[n].append('FLW')
    raw['last_draw_set'] = set(last_draw)

    # ---- 10. AC值/跨距趋势约束 ----
    from itertools import combinations
    ac_vals = []
    span_vals = []
    for _, row in recent_30.iterrows():
        nums = sorted([int(row[c]) for c in target_cols])
        diffs = set(abs(a - b) for a, b in combinations(nums, 2))
        ac_vals.append(len(diffs) - 19)
        span_vals.append(nums[-1] - nums[0])
    ac_mean = np.mean(ac_vals)
    ac_last = ac_vals[-1] if ac_vals else 46
    span_mean = np.mean(span_vals)

    # AC偏高→号码分散→边缘号加分; AC偏低→集中→中间号加分
    if ac_last > ac_mean + 3:
        for n in range(1, 81):
            if n <= 10 or n >= 71:
                scores[n] += 0.8
    elif ac_last < ac_mean - 3:
        for n in range(1, 81):
            if 25 <= n <= 55:
                scores[n] += 0.8
    raw['ac_mean'] = ac_mean
    raw['ac_last'] = ac_last

    return dict(scores), dict(details), raw


# ============================================================
# 综合评分引擎
# ============================================================

def compute_cal_trend(target_date, df, target_cols, lookback=2):
    """
    v6.1.0: 校准分3日趋势信号 (e2_temporal_dynamics实验)
    上升趋势: 33.2% (+8.2pp vs 基线) — 正信号
    下降趋势: 16.3% (-8.7pp vs 基线) — 强负信号

    计算方法: 加载前lookback天的predictions, 计算校准分, 与今日对比。
    返回: {number: trend_score} 正=上升, 负=下降
    """
    from datetime import datetime as dt_cls, timedelta as td_cls
    target_dt = dt_cls.strptime(target_date, '%Y-%m-%d')

    # 收集前N天的校准分
    prev_cal_scores = []
    for days_back in range(1, lookback * 3 + 1):  # 搜索范围扩大以跳过无数据天
        candidate = (target_dt - td_cls(days=days_back)).strftime('%Y-%m-%d')
        prev_pred = load_predictions_raw(candidate)
        if prev_pred is None:
            continue

        # 计算该天的校准分
        prev_cm, _ = compute_cross_model_signals(prev_pred)
        prev_cq = compute_cross_quantile_signals(prev_pred)
        prev_all = {}
        prev_all.update(prev_cm)
        prev_all.update(prev_cq)

        # 提取overdue信号
        prev_train = df[df['date'] < candidate]
        if len(prev_train) >= 50:
            last_seen = {}
            for idx, (_, row) in enumerate(prev_train.iterrows()):
                for c in target_cols:
                    last_seen[int(row[c])] = idx
            total_rows = len(prev_train)
            prev_overdue = {n: total_rows - 1 - last_seen.get(n, -1) for n in range(1, 81)}
            prev_all['OVERDUE_ge8'] = {n for n, gap in prev_overdue.items() if gap >= 8}

        prev_cal = defaultdict(float)
        for signal_key, weight in CALIBRATED_SIGNALS.items():
            matched_key = find_signal_match(signal_key, prev_all)
            if matched_key:
                nums = prev_all[matched_key]
                if isinstance(nums, set):
                    for n in nums:
                        prev_cal[n] += weight

        prev_cal_scores.append(dict(prev_cal))
        if len(prev_cal_scores) >= lookback:
            break

    if not prev_cal_scores:
        return {}

    # 趋势: 今日校准分将在调用方计算, 此处返回历史均值供对比
    # 返回前N天的平均校准分
    avg_prev = defaultdict(float)
    for cal in prev_cal_scores:
        for n, score in cal.items():
            avg_prev[n] += score / len(prev_cal_scores)

    return dict(avg_prev)


def hybrid_scoring(pred_raw, df, target_cols, target_date):
    """
    评分引擎 v6.1.0 — Occam + Temporal Dynamics:
    校准信号评分 + 3日趋势加成。
    e2实验: 上升趋势33.2%(+8.2pp), 下降趋势16.3%(-8.7pp)。
    """
    # ---- 层1: 校准信号 ----
    cm_signals, weighted_consensus = compute_cross_model_signals(pred_raw)
    cq_signals = compute_cross_quantile_signals(pred_raw)

    calibrated_scores = defaultdict(float)
    signal_hits = defaultdict(list)

    all_signals = {}
    all_signals.update(cm_signals)
    all_signals.update(cq_signals)

    # ---- 层4 先行计算(复用overdue/hot, 消除重复) ----
    stat_scores, stat_details, stat_raw = compute_enhanced_stat_signals(
        df, target_cols, target_date
    )

    # v6.4.0: 加权共识信号 (WC = Weighted Consensus)
    for q, wc in weighted_consensus.items():
        for thresh in [6, 7, 8]:
            key = f"WC_q{q}_ge{thresh}"
            all_signals[key] = {n for n, w in wc.items() if w >= thresh}

    # 从stat_raw提取overdue/hot信号, 不再重复计算
    overdue = stat_raw.get('overdue', {})
    overdue_set = {n for n, gap in overdue.items() if gap >= 8}
    all_signals['OVERDUE_ge8'] = overdue_set

    freq = stat_raw.get('freq', {})
    hot_10 = freq.get(10, Counter())
    all_signals['HOT_ge4'] = {n for n, c in hot_10.items() if c >= 4}

    # v6.1.0: CQ_RT_ge9自适应降权 — 60天p>0.10时降权到0.5
    # v6.7.0 (2026-04-17): 扩展到 CQ_RT_ge8 (审计显示 H1 34.8% → H2 26.3%, 同样退化中)
    active_signals = dict(CALIBRATED_SIGNALS)  # 本地副本, 不变异全局
    _cq_rt_downweighted = False
    _cq_rt8_downweighted = False
    try:
        from Tools.signal_health_monitor import compute_signal_rolling_p as _cq_check
        _tracker_p = PRED_DIR / "_signal_health_tracker.json"
        if _tracker_p.exists():
            _cq_status = _cq_check('CQ_RecursiveTabular_ge9', _tracker_p, window=60)
            if _cq_status.get('p_value', 0) > 0.10:
                active_signals['CQ_RecursiveTabular_ge9'] = +0.5
                _cq_rt_downweighted = True
                print(f"  [CQ_RT_ge9] 60天p值={_cq_status['p_value']:.4f}>0.10, 降权 2.8→0.5")

            _cq8_status = _cq_check('CQ_RecursiveTabular_ge8', _tracker_p, window=60)
            if _cq8_status.get('p_value', 0) > 0.10:
                active_signals['CQ_RecursiveTabular_ge8'] = +0.3
                _cq_rt8_downweighted = True
                print(f"  [CQ_RT_ge8] 60天p值={_cq8_status['p_value']:.4f}>0.10, 降权 1.5→0.3")

            # v6.7.0: WC_q0.6_ge7 同样加入 60 天 p>0.10 自适应降权
            _wc_status = _cq_check('WC_q0.6_ge7', _tracker_p, window=60)
            if _wc_status.get('active_days', 0) >= 10 and _wc_status.get('p_value', 0) > 0.10:
                active_signals['WC_q0.6_ge7'] = +0.5
                print(f"  [WC_q0.6_ge7] 60天p值={_wc_status['p_value']:.4f}>0.10, 降权 2.0→0.5")
    except Exception:
        pass  # 首次运行无缓存, 使用原始权重

    for signal_key, weight in active_signals.items():
        matched_key = find_signal_match(signal_key, all_signals)
        if matched_key:
            nums = all_signals[matched_key]
            if isinstance(nums, set):
                for n in nums:
                    calibrated_scores[n] += weight
                    label = signal_key.replace('CM_', '').replace('CQ_', '').replace('WC_', '')
                    signal_hits[n].append((label, weight))

    # ---- 层2: 加权模型共识 ----
    weighted_scores = defaultdict(float)
    for q in BEST_CONSENSUS_QUANTILES:
        if q in weighted_consensus:
            for n, w in weighted_consensus[q].items():
                weighted_scores[n] += w

    # ---- 层3: 分位收敛度 ----
    convergence = compute_convergence_signals(pred_raw)

    # ---- 层5: 日间变动信号 (回测30%, p=0.0004) ----
    delta_scores, delta_prev_date = compute_day_delta_signals(target_date)
    delta_map = delta_scores if delta_scores else {}

    # ---- 附加: 分位斜率 (v4.4.0, 不参与主评分, 用作S/A附加确认) ----
    q_slopes = compute_quantile_slope(pred_raw)

    # v4.9.1: 跨模型族共识 (moved up for tiebreaker use)
    cross_family = compute_cross_family_consensus(pred_raw)

    # ============================================================
    # v6.5.0: 首日新鲜加权 (E17e/f: 新进号码29.9% vs 连续25.9%, +4pp)
    # ============================================================
    prev_cal_pool = set()
    _prev_trend = compute_cal_trend(target_date, df, target_cols, lookback=1)
    if _prev_trend:
        prev_cal_pool = set(_prev_trend.keys())

    today_cal_pool = set(n for n, s in calibrated_scores.items() if s > 0)
    first_day_nums = today_cal_pool - prev_cal_pool  # 今日新进入信号池
    consec_nums = today_cal_pool & prev_cal_pool     # 连续出现

    for n in first_day_nums:
        calibrated_scores[n] *= 1.3  # +30% bonus for first-day entry

    # ============================================================
    # v6.0.1: 纯校准信号评分 (100%)
    # e6深度验证: 日间变动信号在原始层面=随机(25%), v6.1.0趋势已回退
    # v6.3.0: tiebreaker to fix low-area bias (tied unseen numbers)
    # v6.8.0: cross_family (cfm) retired — 40 天前向实测 22.7% (声称 30.7%),
    # 已跌破 25% 随机基线, 替换为 weighted_scores (WC_q0.6 加权共识, 健康信号)
    # ============================================================
    tb = dict(weighted_scores) if weighted_scores else None
    cal_norm = normalize_rank_scores(calibrated_scores, tiebreaker=tb)

    trend_scores = {}  # 保留空dict用于报告兼容

    final_scores = {}
    for n in range(1, 81):
        final_scores[n] = cal_norm[n] * 100

    # ============================================================
    # 负信号惩罚叠加（更积极排除）
    # ============================================================
    # [BUG FIX v4.1] 使用改进的匹配函数查找负信号号码
    neg_nums = set()
    for sig_key, weight in CALIBRATED_SIGNALS.items():
        if weight < -3.0:  # 强负信号
            matched_key = find_signal_match(sig_key, all_signals)
            if matched_key:
                matched = all_signals[matched_key]
                if isinstance(matched, set):
                    neg_nums.update(matched)

    for n in neg_nums:
        # [v4.2] Smooth penalty — also apply reduced penalty for high-cal conflicting numbers
        cal_score = calibrated_scores.get(n, 0)
        if cal_score < 8:
            penalty = 0.6 + 0.4 * min(1.0, max(0, cal_score) / 8.0)  # 0.6~1.0
            final_scores[n] *= penalty
        else:
            # High cal + strong negative = conflicting signal → mild penalty
            final_scores[n] *= 0.9

    # ============================================================
    # v6.0.0: 确认维度简化为1维 (仅校准信号)
    # ============================================================
    confirmations = {}
    sorted_cal = sorted(calibrated_scores.items(), key=lambda x: -x[1])
    top20_cal = set(n for n, _ in sorted_cal[:20])
    # 保留其余top20计算仅用于报告兼容
    sorted_wt = sorted(weighted_scores.items(), key=lambda x: -x[1])
    top20_wt = set(n for n, _ in sorted_wt[:20])
    top20_conv = set(n for n, _ in sorted(convergence.items(), key=lambda x: -x[1])[:20])
    sorted_stat = sorted(stat_scores.items(), key=lambda x: -x[1])
    top20_stat = set(n for n, _ in sorted_stat[:20])
    top20_delta = set(n for n, _ in sorted(delta_map.items(), key=lambda x: -x[1])[:20]) if delta_map else set()

    for n in range(1, 81):
        confirmations[n] = 1 if n in top20_cal else 0

    # v4.6.2: 预测稳定度
    pred_stability = compute_prediction_stability(pred_raw)

    # v4.8.0: WE 9分位矩阵D-1 delta → 激活为评分信号
    # 研究: WE delta≥+3 独有信号=46.2% (p=0.003**), 日均0.47, 83%独立于引擎delta
    we_freq_delta = {}
    if delta_prev_date:
        prev_pred = load_predictions_raw(delta_prev_date)
        if prev_pred and 'WeightedEnsemble' in pred_raw:
            we_freq_today = Counter()
            we_freq_prev = Counter()
            for q in ['0.1','0.2','0.3','0.4','0.5','0.6','0.7','0.8','0.9']:
                if q in pred_raw.get('WeightedEnsemble', {}):
                    for n in pred_raw['WeightedEnsemble'][q]['set']:
                        we_freq_today[n] += 1
                if prev_pred and q in prev_pred.get('WeightedEnsemble', {}):
                    for n in prev_pred['WeightedEnsemble'][q]['set']:
                        we_freq_prev[n] += 1
            for n in range(1, 81):
                d = we_freq_today.get(n, 0) - we_freq_prev.get(n, 0)
                if d != 0:
                    we_freq_delta[n] = d

    # v5.0.0: WE delta≥+3 评分已禁用 (旧证据基于buggy predictions, 新predictions下未验证)
    # 保留we_freq_delta计算用于报告注解, 但不再影响评分

    # v4.9.1: 跨模型族共识 (已移至cal_norm之前作为tiebreaker)

    # v5.0.1: WE高分位独有信号 (26.5%, p=0.034*, WF:25→28%)
    # 仅在q0.7-0.9出现但不在q0.1-0.3出现的号码
    we_high_only = set()
    if 'WeightedEnsemble' in pred_raw:
        we_data = pred_raw['WeightedEnsemble']
        low_union = set()
        high_union = set()
        for q in ['0.1', '0.2', '0.3']:
            if q in we_data:
                low_union |= we_data[q]['set']
        for q in ['0.7', '0.8', '0.9']:
            if q in we_data:
                high_union |= we_data[q]['set']
        we_high_only = high_union - low_union

    return {
        'final': final_scores,
        'calibrated': calibrated_scores,
        'weighted': weighted_scores,
        'convergence': convergence,
        'stat': stat_scores,
        'stat_details': stat_details,
        'stat_raw': stat_raw,
        'delta': delta_map,
        'delta_prev_date': delta_prev_date,
        'q_slopes': q_slopes,
        'pred_stability': pred_stability,
        'we_freq_delta': we_freq_delta,
        'cross_family': cross_family,
        'we_high_only': we_high_only,
        'trend_scores': trend_scores,  # v6.1.0: 3日校准分趋势
        'confirmations': confirmations,
        'signal_hits': signal_hits,
        'first_day_nums': first_day_nums,  # v6.5.0: E17 首日新鲜号码
        'consec_nums': consec_nums,        # v6.5.0: 连续出现号码
        'neg_nums': neg_nums,
        'cm_signals': cm_signals,
        'dim_sets': {
            'cal_top20': top20_cal,
            'wt_top20': top20_wt,
            'conv_top20': top20_conv,
            'stat_top20': top20_stat,
            'delta_top20': top20_delta,
        },
    }


# ============================================================
# 准确率优先选号
# ============================================================

def compute_triple_filter(scoring_result):
    """
    三层过滤器 v4.5.0:
    cal≥Q75 + conv≤Q40 + delta≥Q70 → 34.0% (p=0.000063)
    验证: 前50天34.4%, 后49天36.1%, 参数稳定
    与引擎S级互补: 引擎S级高精度但窄池, 三层过滤器提供独立信号源
    """
    import numpy as np
    cal_arr = np.array([scoring_result['calibrated'].get(n, 0) for n in range(1, 81)])
    conv_arr = np.array([scoring_result.get('convergence', {}).get(n, 0) for n in range(1, 81)])
    delta_arr = np.array([scoring_result.get('delta', {}).get(n, 0) for n in range(1, 81)])

    cal_thr = np.percentile(cal_arr, 75)
    conv_thr = np.percentile(conv_arr, 40)
    delta_thr = np.percentile(delta_arr, 70)

    filtered = set()
    for idx, n in enumerate(range(1, 81)):
        if cal_arr[idx] >= cal_thr and conv_arr[idx] <= conv_thr and delta_arr[idx] >= delta_thr:
            filtered.add(n)
    return filtered


def compute_prediction_stability(pred_raw):
    """
    v4.6.2: 预测稳定度 — 号码在多少个 模型×分位 组合中出现
    Sweet spot [20-29] = 46.6% (p<0.000001), 结合Pool≥2 = 50.5%
    """
    stability = {}
    for n in range(1, 81):
        count = 0
        for model in pred_raw:
            for q_str in pred_raw[model]:
                if n in pred_raw[model][q_str]['set']:
                    count += 1
        stability[n] = count
    return stability


def compute_cross_family_consensus(pred_raw):
    """
    v4.9.1新增: 跨模型族最小共识 (F_cross_family_min)
    Phase 1实验: Top-5 30.7% (p=0.0015**), 独立度88%, Walk-Forward完美稳定
    Phase 2实验: 阈值≥0.22 27.6% (p=0.0086**), 与S★+零交集(独立信号源)

    3个模型族: Chronos族(3模型) / Tabular族(2模型) / DL族(2模型)
    score = min(chronos_rate, tabular_rate, dl_rate)
    高分 = 所有模型族都认为该号码会出现
    """
    families = {
        'chronos': ['Chronos2', 'Chronos2SmallFineTuned', 'ChronosWithRegressor'],
        'tabular': ['DirectTabular', 'RecursiveTabular'],
        'dl': ['TemporalFusionTransformer', 'DeepAR'],
    }
    family_rates = {}
    for fname, members in families.items():
        scores = {}
        for n in range(1, 81):
            votes = 0
            total = 0
            for model in pred_raw:
                if not any(m in model for m in members):
                    continue
                for q_str, data in pred_raw[model].items():
                    total += 1
                    if n in data['set']:
                        votes += 1
            scores[n] = votes / max(total, 1)
        family_rates[fname] = scores

    result = {}
    for n in range(1, 81):
        result[n] = min(family_rates[f].get(n, 0) for f in families)
    return result


def select_accuracy_first(scoring_result):
    """
    准确率优先选号策略 v6.0.0 — Occam's Razor 简化版:
    纯校准分排序, S/A/B/C四级按校准分阈值划分。
    S★/S★+/triple filter/sweet/HV等复杂子策略已移除。
    AVOID: 已禁用 (v6.3.0, P10=0→排除71/80, p=0.17不显著)
    """
    import numpy as np
    final = scoring_result['final']
    cal = scoring_result['calibrated']
    confirms = scoring_result['confirmations']
    neg = scoring_result['neg_nums']
    s_rule = TIER_RULES["S"]
    a_rule = TIER_RULES["A"]
    b_rule = TIER_RULES["B"]
    c_rule = TIER_RULES["C"]

    sorted_final = sorted(final.items(), key=lambda x: -x[1])

    # S级: 校准分>=阈值
    tier_s = [(n, final[n], cal.get(n, 0), confirms[n])
              for n, _ in sorted_final
              if cal.get(n, 0) >= s_rule["min_calibrated"]
              and n not in neg]

    # v6.0.0: S★ = S (无额外过滤), S★+ = S (无triple filter补充)
    tier_s_star = list(tier_s)
    tier_s_regular = []
    triple_top5_supplement = []

    s_set = set(x[0] for x in tier_s)

    # A级: 校准分>=阈值, 不在S中
    tier_a = [(n, final[n], cal.get(n, 0), confirms[n])
              for n, _ in sorted_final
              if cal.get(n, 0) >= a_rule["min_calibrated"]
              and n not in neg
              and n not in s_set]
    if a_rule["top_limit"]:
        tier_a = tier_a[:a_rule["top_limit"]]

    # B级: Top-15中非S/A
    seen = s_set | set(x[0] for x in tier_a)
    tier_b = [(n, final[n], cal.get(n, 0), confirms[n])
              for n, _ in sorted_final[:b_rule["top_limit"]]
              if n not in neg and n not in seen]

    # C级: Top-20中非S/A/B
    seen.update(x[0] for x in tier_b)
    tier_c = [(n, final[n], cal.get(n, 0), confirms[n])
              for n, _ in sorted_final[:c_rule["top_limit"]]
              if n not in seen]

    # AVOID: 已禁用 (v6.3.0)
    # 100天回测: P10=0(100%天), AVOID排除~71/80号码, 命中率24.5%(p=0.17不显著)
    # 之前报告的"21.7% p=0.004"无法复现; AVOID阻塞Delta等正信号
    avoid_cal = set()
    avoid = []

    # 跨族共识 (保留, 独立信号源)
    cross_family = scoring_result.get('cross_family', {})
    cfm_sorted = sorted(cross_family.items(), key=lambda x: -x[1])
    cfm_top5 = sorted(n for n, s in cfm_sorted[:5] if s >= 0.20)
    cfm_top10 = sorted(n for n, s in cfm_sorted[:10] if s >= 0.15)

    # 稳定度和注解 (保留用于报告)
    pred_stab = scoring_result.get('pred_stability', {})
    s_star_plus_set = set(x[0] for x in tier_s_star)
    s_star_sweet = sorted(n for n in s_star_plus_set if 20 <= pred_stab.get(n, 0) <= 29)
    s_star_hv = sorted(n for n in s_star_plus_set if pred_stab.get(n, 0) >= 25)

    delta_map = scoring_result.get('delta', {})
    we_freq_delta = scoring_result.get('we_freq_delta', {})
    vote_annotations = {}
    for n in s_star_plus_set:
        votes = pred_stab.get(n, 0)
        delta_val = delta_map.get(n, 0)
        we_d = we_freq_delta.get(n, 0)
        vote_annotations[n] = {
            'votes': votes,
            'delta': delta_val,
            'high_vote': votes >= 25,
            'falling': delta_val <= -3,
            'rising': delta_val >= 3,
            'contrarian': delta_val <= -3,
            'we_delta': we_d,
            'we_surge': we_d >= 3,
        }

    return {
        'S': tier_s,
        'S_star': tier_s_star,
        'S_star_supplement': triple_top5_supplement,
        'S_star_sweet': s_star_sweet,
        'S_star_hv': s_star_hv,
        'cfm_top5': cfm_top5,
        'cfm_top10': cfm_top10,
        'S_regular': tier_s_regular,
        'S_filter': [],  # v6.0.0: 三层过滤已移除
        'A': tier_a,
        'B': tier_b,
        'C': tier_c,
        'avoid': avoid,
        'avoid_cal': sorted(avoid_cal),
        'avoid_hv_falling': [],  # v6.0.0: 简化AVOID
        'all_sorted': sorted_final,
        'vote_annotations': vote_annotations,
    }


# ============================================================
# 回测引擎
# ============================================================

def backtest(df, target_cols, start_date=None, periods=BACKTEST_WINDOW_PERIODS, verbose=False):
    """全量回测"""
    test_dates = resolve_backtest_dates(df[['date']], start_date=start_date, periods=periods)
    results = defaultdict(list)
    eligible_days = 0

    for date_str in test_dates:
        actual = get_actual(df, target_cols, date_str)
        if actual is None:
            continue
        pred_raw = load_predictions_raw(date_str)
        if pred_raw is None:
            continue
        train_df = df[df['date'] < pd.Timestamp(date_str)]
        if len(train_df) < 100:
            continue
        eligible_days += 1

        # Pass truncated df to prevent look-ahead bias
        sr = hybrid_scoring(pred_raw, train_df, target_cols, date_str)
        sel = select_accuracy_first(sr)

        # S+A级
        sa_nums = set(n for n, _, _, _ in sel['S'] + sel['A'])
        if sa_nums:
            hits = len(actual & sa_nums)
            results['S+A'].append({
                'date': date_str, 'pool': len(sa_nums), 'hits': hits,
                'prec': hits / len(sa_nums), 'nums': sorted(sa_nums),
                'hit_nums': sorted(actual & sa_nums)})

        # S级(原始)
        s_nums = set(n for n, _, _, _ in sel['S'])
        if s_nums:
            hits = len(actual & s_nums)
            results['S'].append({
                'date': date_str, 'pool': len(s_nums), 'hits': hits,
                'prec': hits / len(s_nums), 'nums': sorted(s_nums),
                'hit_nums': sorted(actual & s_nums)})

        # S★级(v4.6.1 Ultra-S): S ∩ (conv_low ∪ slope_neg) ∩ overdue<8
        s_star_nums = set(n for n, _, _, _ in sel.get('S_star', []))
        if s_star_nums:
            hits = len(actual & s_star_nums)
            results['S*'].append({
                'date': date_str, 'pool': len(s_star_nums), 'hits': hits,
                'prec': hits / len(s_star_nums), 'nums': sorted(s_star_nums),
                'hit_nums': sorted(actual & s_star_nums)})

        # S★+级(v4.6.1): S★ ∪ (triple∩Top-5)
        s_star_plus_nums = s_star_nums | set(n for n, _, _, _ in sel.get('S_star_supplement', []))
        if s_star_plus_nums:
            hits = len(actual & s_star_plus_nums)
            results['S*+'].append({
                'date': date_str, 'pool': len(s_star_plus_nums), 'hits': hits,
                'prec': hits / len(s_star_plus_nums), 'nums': sorted(s_star_plus_nums),
                'hit_nums': sorted(actual & s_star_plus_nums)})

        # v4.9.2: S★+p2 — S★+ Pool≥2 (排除Pool=1天, 回测+8pp)
        if len(s_star_plus_nums) >= 2:
            hits = len(actual & s_star_plus_nums)
            results['S*+p2'].append({
                'date': date_str, 'pool': len(s_star_plus_nums), 'hits': hits,
                'prec': hits / len(s_star_plus_nums), 'nums': sorted(s_star_plus_nums),
                'hit_nums': sorted(actual & s_star_plus_nums)})

        # v4.6.3: S★+sweet — S★+ ∩ Stab[20-29]
        s_star_sweet_nums = set(sel.get('S_star_sweet', []))
        if s_star_sweet_nums:
            hits = len(actual & s_star_sweet_nums)
            results['S*+sweet'].append({
                'date': date_str, 'pool': len(s_star_sweet_nums), 'hits': hits,
                'prec': hits / len(s_star_sweet_nums), 'nums': sorted(s_star_sweet_nums),
                'hit_nums': sorted(actual & s_star_sweet_nums)})

        # v4.7.0: S★++highVote — S★+ AND votes≥25 (研究: 46.4%)
        vote_ann = sel.get('vote_annotations', {})
        s_star_hv_nums = set(n for n in s_star_plus_nums if vote_ann.get(n, {}).get('high_vote', False))
        if s_star_hv_nums:
            hits = len(actual & s_star_hv_nums)
            results['S*+HV'].append({
                'date': date_str, 'pool': len(s_star_hv_nums), 'hits': hits,
                'prec': hits / len(s_star_hv_nums), 'nums': sorted(s_star_hv_nums),
                'hit_nums': sorted(actual & s_star_hv_nums)})

        # v4.7.0: S★++falling — S★+ AND delta≤-3 (研究: 60.0%, n=30)
        s_star_fall_nums = set(n for n in s_star_plus_nums if vote_ann.get(n, {}).get('falling', False))
        if s_star_fall_nums:
            hits = len(actual & s_star_fall_nums)
            results['S*+fall'].append({
                'date': date_str, 'pool': len(s_star_fall_nums), 'hits': hits,
                'prec': hits / len(s_star_fall_nums), 'nums': sorted(s_star_fall_nums),
                'hit_nums': sorted(actual & s_star_fall_nums)})

        # v4.9.1: 跨族共识Top-5 (实验: 30.7%, p=0.0015**, 独立信号源)
        cfm_top5_nums = set(sel.get('cfm_top5', []))
        if cfm_top5_nums:
            hits = len(actual & cfm_top5_nums)
            results['CFM_top5'].append({
                'date': date_str, 'pool': len(cfm_top5_nums), 'hits': hits,
                'prec': hits / len(cfm_top5_nums), 'nums': sorted(cfm_top5_nums),
                'hit_nums': sorted(actual & cfm_top5_nums)})

        # v5.0.1: WE高分位独有 (26.5%, p=0.034*)
        we_high_only_nums = sr.get('we_high_only', set())
        if we_high_only_nums:
            hits = len(actual & we_high_only_nums)
            results['WE_high'].append({
                'date': date_str, 'pool': len(we_high_only_nums), 'hits': hits,
                'prec': hits / len(we_high_only_nums), 'nums': sorted(we_high_only_nums),
                'hit_nums': sorted(actual & we_high_only_nums)})

        # v4.7.0: AVOID拆分跟踪
        avoid_nums = set(sel.get('avoid', []))
        if avoid_nums:
            hits = len(actual & avoid_nums)
            results['AVOID'].append({
                'date': date_str, 'pool': len(avoid_nums), 'hits': hits,
                'prec': hits / len(avoid_nums), 'nums': sorted(avoid_nums),
                'hit_nums': sorted(actual & avoid_nums)})

        # S+级(v4.5.0): S级 ∪ 三层过滤补充
        s_plus_nums = s_nums | set(n for n, _, _, _ in sel.get('S_filter', []))
        if s_plus_nums:
            hits = len(actual & s_plus_nums)
            results['S+'].append({
                'date': date_str, 'pool': len(s_plus_nums), 'hits': hits,
                'prec': hits / len(s_plus_nums), 'nums': sorted(s_plus_nums),
                'hit_nums': sorted(actual & s_plus_nums)})

        # 固定池
        sorted_final = sel['all_sorted']
        for k in [5, 8, 10, 15, 20]:
            nums = set(n for n, _ in sorted_final[:k])
            hits = len(actual & nums)
            results[f'top{k}'].append({
                'date': date_str, 'pool': k, 'hits': hits,
                'prec': hits / k, 'nums': sorted(nums),
                'hit_nums': sorted(actual & nums)})

        # 确认>=2 的号码
        conf2_nums = set(n for n in range(1, 81) if sr['confirmations'][n] >= 2)
        # 限制在top25
        top25 = set(n for n, _ in sorted_final[:25])
        conf2_nums &= top25
        if conf2_nums:
            hits = len(actual & conf2_nums)
            results['conf>=2'].append({
                'date': date_str, 'pool': len(conf2_nums), 'hits': hits,
                'prec': hits / len(conf2_nums), 'nums': sorted(conf2_nums),
                'hit_nums': sorted(actual & conf2_nums)})

        if verbose:
            ss_h = len(actual & s_star_nums) if s_star_nums else 0
            ss_str = f"S*[{len(s_star_nums)}]→{ss_h}" if s_star_nums else "S*=[]"
            ssp_h = len(actual & s_star_plus_nums) if s_star_plus_nums else 0
            ssp_str = f"S*+[{len(s_star_plus_nums)}]→{ssp_h}" if s_star_plus_nums else "S*+=[]"
            s_str = f"S[{len(s_nums)}]→{len(actual & s_nums)}" if s_nums else "S=[]"
            top5_hits = len(actual & set(n for n, _ in sorted_final[:5]))
            print(f"  {date_str}: {ss_str} {ssp_str} {s_str} top5→{top5_hits}")

    resolved_window = describe_backtest_window(df[['date']], start_date=start_date, periods=periods)
    results['_meta'] = {
        'eligible_days': eligible_days,
        'start_date': resolved_window['start_date'],
        'end_date': resolved_window['end_date'],
        'periods': resolved_window['periods'],
    }
    return results


def print_backtest_results(results):
    """打印回测结果"""
    meta = results.get('_meta', {})
    eligible_days = meta.get('eligible_days', 0)
    print(f"\n{'Strategy':<12} {'Active':<6} {'Elig':<6} {'Cover':<8} {'AvgPool':<8} "
          f"{'SelPrec':<9} {'Lift':<8} {'p-exact':<10} {'Sig'}")
    print("-" * 92)

    for key in ['S*', 'S*+', 'S*+p2', 'S*+sweet', 'S*+HV', 'S*+fall', 'CFM_top5', 'WE_high', 'S', 'S+', 'S+A', 'conf>=2', 'top5', 'top8', 'top10', 'top15', 'top20', 'AVOID']:
        data = results.get(key, [])
        if not data:
            print(f"  {key:<12} {0:<6} {eligible_days:<6} {0:<8.1%} {0:<8.1f} "
                  f"{0:<9.1%} {0:+6.1f}% {1.0:<10.4f} ")
            continue

        summary = summarize_strategy_results(data, eligible_days=eligible_days)
        p_value = summary['p_value_exact']
        sig = '***' if p_value < 0.001 else '**' if p_value < 0.01 else '*' if p_value < 0.05 else ''

        print(f"  {key:<12} {summary['days']:<6} {summary['eligible_days']:<6} "
              f"{summary['coverage']:<8.1%} {summary['avg_pool']:<8.1f} "
              f"{summary['selection_precision']:<9.1%} {summary['lift']:+6.1f}% "
              f"{p_value:<10.4f} {sig}")


# ============================================================
# 日间变动信号 (Day-Delta)
# ============================================================

def compute_day_delta_signals(target_date):
    """
    Compute day-over-day consensus change signals.
    Returns {number: composite_score} or None if no previous day available.
    """
    from datetime import datetime as dt_cls, timedelta as td_cls

    target_dt = dt_cls.strptime(target_date, '%Y-%m-%d')
    # Try previous dates (skip gaps)
    prev_date = None
    for days_back in range(1, 5):
        candidate = (target_dt - td_cls(days=days_back)).strftime('%Y-%m-%d')
        if (PRED_DIR / candidate / 'predictions.csv').exists():
            prev_date = candidate
            break

    if prev_date is None:
        return None, None

    today_preds = load_predictions_raw(target_date)
    yest_preds = load_predictions_raw(prev_date)
    if today_preds is None or yest_preds is None:
        return None, None

    # v4.7.0: 保持核心4分位, q0.3/q0.6测试后发现引入噪声降低Top-5精度
    q_weights = {'0.8': 2.5, 'mean': 2.0, '0.5': 1.5, '0.2': 1.0}
    scores = defaultdict(float)

    for q_str, w in q_weights.items():
        t_counter = Counter()
        y_counter = Counter()
        for m in today_preds:
            if q_str in today_preds[m]:
                for n in today_preds[m][q_str]['set']:
                    t_counter[n] += 1
        for m in yest_preds:
            if q_str in yest_preds[m]:
                for n in yest_preds[m][q_str]['set']:
                    y_counter[n] += 1

        for n in range(1, 81):
            delta = t_counter.get(n, 0) - y_counter.get(n, 0)
            if delta != 0:
                scores[n] += delta * w

    return dict(scores), prev_date


# ============================================================
# 分位画像分析 (来自 KL8_QUANTILE_SYSTEM_INSIGHTS.md Section 2)
# ============================================================

def compute_quantile_slope(pred_raw):
    """
    v4.4.0新增: 分位斜率信号
    对每个号码计算q0.1→q0.8的投票数斜率(slope = votes_q0.8 - votes_q0.1)
    回测验证: slope Top-5 = 28.0% (+3.0pp lift), slope>=3 = 27.2% (+2.2pp)
    用作S/A级附加确认信号, 不参与主评分层
    """
    slopes = {}
    for n in range(1, 81):
        q_votes = defaultdict(int)
        for m in pred_raw:
            for q_str, data in pred_raw[m].items():
                if q_str == 'mean':
                    continue
                if n in data['set']:
                    q_votes[q_str] += 1
        v_q01 = q_votes.get('0.1', 0)
        v_q08 = q_votes.get('0.8', 0)
        slopes[n] = v_q08 - v_q01
    return slopes


def compute_quantile_profile(pred_raw, numbers):
    """
    计算号码的分位画像: 总票数, 峰值分位, spread (跨分位宽度)
    对应 INSIGHTS Section 2 的校准维度:
    - 总票数甜蜜区: 25-29票 (27.1%, +2.1pp)
    - 峰值分位两端效应: peak_q0.3/q0.8最优
    - Spread≥6: 28.9% (+3.9pp)
    """
    profiles = {}
    for n in numbers:
        total_votes = 0
        q_votes = defaultdict(int)
        for m in pred_raw:
            for q_str, data in pred_raw[m].items():
                if n in data['set']:
                    total_votes += 1
                    q_votes[q_str] += 1

        # Peak quantile: 最多模型预测该号码的分位数
        peak_q = max(q_votes, key=q_votes.get) if q_votes else 'N/A'
        # Spread: 至少3个模型预测的分位数个数
        spread = sum(1 for q, cnt in q_votes.items() if cnt >= 3)

        # 评价
        vote_tag = '甜蜜区' if 25 <= total_votes <= 29 else '过度共识' if total_votes >= 30 else '偏低' if total_votes <= 10 else ''
        peak_tag = '最优' if peak_q in ('0.3', '0.8') else ''
        spread_tag = '强' if spread >= 6 else '中' if spread >= 4 else ''

        profiles[n] = {
            'total_votes': total_votes,
            'peak_q': peak_q,
            'spread': spread,
            'vote_tag': vote_tag,
            'peak_tag': peak_tag,
            'spread_tag': spread_tag,
        }
    return profiles


def compute_hit_streak(
    target_date: str,
    df: pd.DataFrame,
    target_cols: list[str],
    strategy: str = 'top5',
    threshold: float = BACKTEST_BASELINE_HIT_RATE,
) -> int:
    """计算连续命中天数 (回溯, 不含target_date).

    从target_date前一天开始, 回溯检查每天的预测报告JSON,
    连续命中率>threshold的天数即为streak.
    """
    target_dt = datetime.strptime(target_date, '%Y-%m-%d')
    streak = 0

    for days_back in range(1, 30):
        candidate = (target_dt - timedelta(days=days_back)).strftime('%Y-%m-%d')
        json_path = PRED_DIR / candidate / "daily_report.json"
        if not json_path.exists():
            continue

        actual = get_actual(df, target_cols, candidate)
        if actual is None:
            continue

        try:
            with open(json_path) as f:
                report_data = json.load(f)
        except (json.JSONDecodeError, OSError):
            break

        nums = report_data.get(strategy, [])
        if not nums:
            break

        hit_rate = len(actual & set(nums)) / len(nums) if nums else 0.0
        if hit_rate > threshold:
            streak += 1
        else:
            break

    return streak


def verify_yesterday(df, target_cols, target_date):
    """
    验证昨日预测结果 (来自 findings.md Section 6 的方法论)
    """
    from datetime import datetime as dt_cls, timedelta as td_cls
    target_dt = dt_cls.strptime(target_date, '%Y-%m-%d')

    # 寻找有预测且有实际开奖的最近日期
    for days_back in range(1, 5):
        candidate = (target_dt - td_cls(days=days_back)).strftime('%Y-%m-%d')
        pred_raw = load_predictions_raw(candidate)
        actual = get_actual(df, target_cols, candidate)
        if pred_raw is not None and actual is not None:
            # Load yesterday's report.json
            json_path = PRED_DIR / candidate / "daily_report.json"
            if json_path.exists():
                with open(json_path) as f:
                    report_data = json.load(f)
                return candidate, report_data, actual
    return None, None, None


# ============================================================
# v6.2.0: 固定格子详情 + 公式V2/V3选号池
# ============================================================

def _show_fixed_cells_and_formulas(p, target_date: str) -> None:
    """在日报中显示WE固定18格子号码 + 公式V2/V3选号池."""
    from Tools.we_grid_picker import _load_we_matrix, QUANTILES, WE_FIXED_10_CELLS

    we = _load_we_matrix(target_date)
    if we is None:
        return

    # --- 固定18格子号码明细 ---
    p("### WE固定18格子号码 (E13 v2.3)")
    p()
    p("| # | 格子 | 号码 | WF% |")
    p("|----|------|------|-----|")
    wf_rates = [38.1, 35.7, 34.5, 34.5, 33.3, 33.3, 33.3, 33.3,
                32.1, 32.1, 32.1, 32.1, 32.1, 32.1, 32.1, 30.9, 30.9, 30.9]
    fixed_nums = []
    for idx, (qi, ci) in enumerate(WE_FIXED_10_CELLS):
        val = we[QUANTILES[qi]][ci]
        val = int(round(max(1, min(80, val))))
        fixed_nums.append(val)
        wf = wf_rates[idx] if idx < len(wf_rates) else 30.0
        p(f"| {idx+1} | q{QUANTILES[qi]}×#{ci+1} | **{val:02d}** | {wf:.1f}% |")
    unique_fixed = sorted(set(fixed_nums))
    p()
    p(f"**18格子去重**: {', '.join(f'{n:02d}' for n in unique_fixed)} ({len(unique_fixed)}个不同号码)")
    p()

    # --- 公式V2/V3选号池 ---
    grid = {}
    for qi, q in enumerate(QUANTILES):
        if q in we:
            grid[qi] = [int(round(max(1, min(80, we[q][ci])))) for ci in range(20)]

    def _quantile_row_nums(qi: int) -> set:
        return set(grid.get(qi, []))

    def _ge3_consensus() -> set:
        """≥3分位共识号码."""
        from collections import Counter
        counts = Counter()
        for qi in range(9):
            for v in grid.get(qi, []):
                counts[v] += 1
        return {n for n, c in counts.items() if c >= 3}

    ge3 = _ge3_consensus()

    # V2: (q0.4∪q0.6∪q0.7∪q0.8) - (q0.2∩q0.5) - (q0.4∩q0.5) - ge3
    v2_union = _quantile_row_nums(3) | _quantile_row_nums(5) | _quantile_row_nums(6) | _quantile_row_nums(7)
    v2_excl_q02q05 = _quantile_row_nums(1) & _quantile_row_nums(4)
    v2_excl_q04q05 = _quantile_row_nums(3) & _quantile_row_nums(4)
    v2_pool = v2_union - v2_excl_q02q05 - v2_excl_q04q05 - ge3

    # V3: (q0.1∪q0.4∪q0.8) - ge3
    v3_union = _quantile_row_nums(0) | _quantile_row_nums(3) | _quantile_row_nums(7)
    v3_pool = v3_union - ge3

    p("### 公式V2选号池 (q0.4∪q0.6∪q0.7∪q0.8 − 减法 − ≥3共识)")
    p()
    v2_sorted = sorted(v2_pool)
    p(f"**V2入选 ({len(v2_sorted)}个)**: {', '.join(f'{n:02d}' for n in v2_sorted)}")
    v2_excluded = sorted(v2_union - v2_pool)
    if v2_excluded:
        p(f"V2排除 ({len(v2_excluded)}个): ~~{', '.join(f'{n:02d}' for n in v2_excluded)}~~")
        excl_by_ge3 = sorted(v2_union & ge3)
        excl_by_pair = sorted((v2_excl_q02q05 | v2_excl_q04q05) & v2_union - ge3)
        if excl_by_ge3:
            p(f"  ↳ ≥3共识排除: {', '.join(f'{n:02d}' for n in excl_by_ge3)}")
        if excl_by_pair:
            p(f"  ↳ 反向共识排除: {', '.join(f'{n:02d}' for n in excl_by_pair)}")
    p()

    p("### 公式V3选号池 (q0.1∪q0.4∪q0.8 − ≥3共识) [E13推荐]")
    p()
    v3_sorted = sorted(v3_pool)
    p(f"**V3入选 ({len(v3_sorted)}个)**: {', '.join(f'{n:02d}' for n in v3_sorted)}")
    v3_excluded = sorted(v3_union - v3_pool)
    if v3_excluded:
        p(f"V3排除 ({len(v3_excluded)}个): ~~{', '.join(f'{n:02d}' for n in v3_excluded)}~~")
    p()

    # 交集分析
    v2v3_common = sorted(v2_pool & v3_pool)
    v2_only = sorted(v2_pool - v3_pool)
    v3_only = sorted(v3_pool - v2_pool)
    p(f"V2∩V3共同 ({len(v2v3_common)}个): **{', '.join(f'{n:02d}' for n in v2v3_common)}**")
    if v2_only:
        p(f"V2独有 ({len(v2_only)}个): {', '.join(f'{n:02d}' for n in v2_only)}")
    if v3_only:
        p(f"V3独有 ({len(v3_only)}个): {', '.join(f'{n:02d}' for n in v3_only)}")
    p()


def _show_comprehensive_top20(p, target_date: str, df, target_cols, sr):
    """
    综合概率Top-20推荐 — 融合所有E15-E25研究结论.

    评分维度:
    1. 校准信号分 (CM/WC/CQ/OD from engine)
    2. 去重位置分 (first-occurrence in high-performing row/col)
    3. D-1新鲜度 (排除昨开)
    4. 冷号加成 (≥4期未出 +1)
    5. 负信号惩罚 (热号-1, D-3回声-2, ≥4行-0.5)
    6. 首日新进加成 (新进入grid +0.5)
    """
    from Tools.we_grid_picker import _load_we_matrix, QUANTILES

    we = _load_we_matrix(target_date)
    if we is None:
        return

    # Build grid
    grid = np.zeros((9, 20), dtype=int)
    for qi, q in enumerate(QUANTILES):
        if q in we:
            for ci in range(20):
                grid[qi, ci] = we[q][ci]

    # Dedup: collect unique numbers with position info
    seen = set()
    num_info = {}  # {num: {row, col, row_count, first_occ}}
    for r in range(9):
        for c in range(20):
            v = int(grid[r, c])
            if v < 1 or v > 80:
                continue
            if v not in seen:
                seen.add(v)
                num_info[v] = {'row': r, 'col': c, 'row_count': 1, 'first': True}
            else:
                num_info[v]['row_count'] += 1

    # Yesterday actual
    train_df = df[df['date'] < target_date]
    prev_dates = sorted(train_df['date'].dt.strftime('%Y-%m-%d').unique())
    yest_actual = set()
    if prev_dates:
        ya = get_actual(df, target_cols, prev_dates[-1])
        if ya:
            yest_actual = set(ya)

    # D-2, D-3 actuals
    d2_actual = set()
    d3_actual = set()
    if len(prev_dates) >= 2:
        ya2 = get_actual(df, target_cols, prev_dates[-2])
        if ya2:
            d2_actual = set(ya2)
    if len(prev_dates) >= 3:
        ya3 = get_actual(df, target_cols, prev_dates[-3])
        if ya3:
            d3_actual = set(ya3)

    # Cold: not in last 4 draws
    recent_4 = set()
    for pd_ in prev_dates[-4:]:
        a = get_actual(df, target_cols, pd_)
        if a:
            recent_4 |= set(a)

    # Hot: ≥3 in last 5 draws
    from collections import Counter as _Counter
    hot_count = _Counter()
    for pd_ in prev_dates[-5:]:
        a = get_actual(df, target_cols, pd_)
        if a:
            for n in a:
                hot_count[n] += 1
    hot_nums = {n for n, c in hot_count.items() if c >= 3}

    # Yesterday grid (for first-day detection)
    yest_grid_nums = set()
    if prev_dates:
        yest_we = _load_we_matrix(prev_dates[-1])
        if yest_we:
            for q in QUANTILES:
                if q in yest_we:
                    for ci in range(20):
                        v = yest_we[q][ci]
                        if 1 <= v <= 80:
                            yest_grid_nums.add(v)

    # Calibrated scores from engine
    cal_scores = sr.get('calibrated', {})

    # ═══ Compute comprehensive score ═══
    scores = {}
    for n in num_info:
        s = 0.0
        reasons = []

        # 1. Calibration signal (dominant, ×5 weight)
        cal = cal_scores.get(n, 0)
        if cal > 0:
            s += cal * 5
            reasons.append(f'校准{cal:.1f}')

        # 2. D-1 freshness (hard exclude)
        if n in yest_actual:
            s -= 100  # Exclude
            reasons.append('昨开排除')
            scores[n] = (s, reasons)
            continue

        # 3. Cold bonus (≥4期未出, E24: 26.0% p=0.04)
        if n not in recent_4:
            s += 3.0
            reasons.append('冷号+3')

        # 4. Hot penalty (E24: 23.5%, negative)
        if n in hot_nums:
            s -= 4.0
            reasons.append('⚠热号-4')

        # 5. D-3 echo penalty (E25: 23.2%, strongest negative)
        if n in d3_actual:
            s -= 5.0
            reasons.append('⚠D3回-5')

        # 6. D-2 echo penalty (E25: 24.0%)
        if n in d2_actual:
            s -= 3.0
            reasons.append('⚠D2回-3')

        # 7. ≥4行 penalty (E25: 24.1%)
        if num_info[n]['row_count'] >= 4:
            s -= 2.0
            reasons.append(f'⚠{num_info[n]["row_count"]}行-2')

        # 8. First-day entry bonus (E17: +4pp)
        if n not in yest_grid_nums:
            s += 2.0
            reasons.append('新进+2')

        # 9. Position bonus (E23: top rows/cols)
        row = num_info[n]['row']
        col = num_info[n]['col']
        # q0.1, q0.4, q0.5 are strong rows (E23)
        if row in [0, 3, 4]:
            s += 1.0
            reasons.append(f'强行+1')
        # Col #6(idx5), #3(idx2), #4(idx3) are strong (E23)
        if col in [5, 2, 3]:
            s += 1.0
            reasons.append(f'强列+1')

        scores[n] = (s, reasons)

    # Rank by score
    ranked = sorted(scores.items(), key=lambda x: -x[1][0])
    # Filter out excluded (score < -50)
    ranked = [(n, s, r) for n, (s, r) in ranked if s > -50]

    top20 = ranked[:20]
    top25 = ranked[:25]
    top30 = ranked[:30]

    p("### 综合概率Top-20推荐 (E15-E25全维度)")
    p()
    p("> 融合: 校准信号 + 去重位置 + D-1新鲜 + 冷号 + 负信号排除 + 首日效应")
    p()

    p("| 排名 | 号码 | 综合分 | 评分依据 |")
    p("|------|------|--------|---------|")
    for i, (n, score, reasons) in enumerate(top20):
        reason_str = ', '.join(reasons) if reasons else '基础分'
        star = '★' if score >= 20 else '●' if score >= 5 else ''
        p(f"| {i+1} | **{n:02d}** {star} | {score:.1f} | {reason_str} |")
    p()

    # Number list for easy copy
    top20_nums = sorted(n for n, _, _ in top20)
    top25_nums = sorted(n for n, _, _ in top25)
    top30_nums = sorted(n for n, _, _ in top30)

    p(f"**Top-20号码**: {', '.join(f'{n:02d}' for n in top20_nums)}")
    p(f"**Top-25号码**: {', '.join(f'{n:02d}' for n in top25_nums)}")
    p(f"**Top-30号码**: {', '.join(f'{n:02d}' for n in top30_nums)}")
    p()

    # Density predictions
    p("**预期密度 (基于回测):**")
    p()
    p("| 池大小 | 预期命中 | 预期密度 | 说明 |")
    p("|--------|---------|---------|------|")
    for pool_size, label in [(20, 'Top-20'), (25, 'Top-25'), (30, 'Top-30')]:
        # Estimate: base 25% + avg lift from included signals
        pool = ranked[:pool_size]
        avg_score = sum(s for _, s, _ in pool) / len(pool) if pool else 0
        # Higher scores → slightly higher hit rate (bounded by ~27%)
        est_rate = min(0.28, 0.25 + min(avg_score * 0.001, 0.03))
        est_hits = est_rate * pool_size
        p(f"| {label}({pool_size}) | ~{est_hits:.0f}个 | ~{est_rate*100:.0f}% | avg分={avg_score:.1f} |")
    p()

    # High-density sub-pools
    p("**高密度精选:**")
    p()
    # Numbers with score ≥ 10 (strong signals)
    strong = [(n, s) for n, s, _ in ranked if s >= 10]
    if strong:
        strong_nums = sorted(n for n, _ in strong)
        p(f"- **极强信号 (分≥10)**: {', '.join(f'{n:02d}' for n in strong_nums)} ({len(strong)}个)")
    medium = [(n, s) for n, s, _ in ranked if 5 <= s < 10]
    if medium:
        med_nums = sorted(n for n, _ in medium)
        p(f"- **强信号 (分5-9)**: {', '.join(f'{n:02d}' for n in med_nums)} ({len(medium)}个)")
    mild = [(n, s) for n, s, _ in ranked if 2 <= s < 5]
    if mild:
        mild_nums = sorted(n for n, _ in mild)
        p(f"- **中信号 (分2-4)**: {', '.join(f'{n:02d}' for n in mild_nums)} ({len(mild)}个)")
    p()


def _show_dedup_d1_stats(p, target_date: str, df, target_cols):
    """
    去重+D-1新鲜度 行列组合回测统计 (写入日报).
    E23/E24验证: dedup+D-1 best per-row/col rates.
    """
    from Tools.we_grid_picker import _load_we_matrix, QUANTILES
    from kl8Forecasting.backtest_window import resolve_backtest_dates

    BACKTEST_START = "2025-08-16"
    dates = resolve_backtest_dates(df, start_date=BACKTEST_START)
    # Limit to most recent 60 days for speed
    dates = dates[-60:]

    Q_LABELS = ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"]

    # Per-row and per-col stats: dedup + exclude D-1
    row_stats = [{} for _ in range(9)]  # {h, t}
    col_stats = [{} for _ in range(20)]
    for r in range(9):
        row_stats[r] = {'h': 0, 't': 0}
    for c in range(20):
        col_stats[c] = {'h': 0, 't': 0}

    n_days = 0
    for i, date_str in enumerate(dates):
        actual = get_actual(df, target_cols, date_str)
        we = _load_we_matrix(date_str)
        if actual is None or we is None:
            continue
        # Build grid
        grid = np.zeros((9, 20), dtype=int)
        for qi, q in enumerate(QUANTILES):
            if q in we:
                for ci in range(20):
                    grid[qi, ci] = we[q][ci]
        # Yesterday's actual
        prev_dates = [d for d in dates[:i] if d < date_str]
        yest_actual = set()
        if prev_dates:
            ya = get_actual(df, target_cols, prev_dates[-1])
            if ya:
                yest_actual = set(ya)

        actual_set = set(actual)
        seen = set()
        n_days += 1
        for r in range(9):
            for c in range(20):
                v = int(grid[r, c])
                if v < 1 or v > 80 or v in seen:
                    continue
                seen.add(v)
                if v in yest_actual:
                    continue  # D-1 exclusion
                row_stats[r]['t'] += 1
                col_stats[c]['t'] += 1
                if v in actual_set:
                    row_stats[r]['h'] += 1
                    col_stats[c]['h'] += 1

    if n_days < 10:
        return

    p("### 去重+D-1新鲜度 行列回测 (近60天)")
    p()
    p(f"> 回测{n_days}天 | 去重(first-occurrence) + 排除昨日开奖号码")
    p()

    # Row stats
    p("| 分位 | 命中/总 | 命中率 | vs25% |")
    p("|------|--------|--------|-------|")
    for r in range(9):
        s = row_stats[r]
        if s['t'] < 10:
            continue
        rate = s['h'] / s['t']
        lift = rate - 0.25
        sig = '★' if lift > 0.015 else ''
        p(f"| q{Q_LABELS[r]} | {s['h']}/{s['t']} | {rate*100:.1f}% | {lift*100:+.1f}pp {sig} |")
    p()

    # Col stats sorted by rate
    col_ranked = []
    for c in range(20):
        s = col_stats[c]
        if s['t'] > 0:
            col_ranked.append((c, s['h'] / s['t'], s['h'], s['t']))
    col_ranked.sort(key=lambda x: -x[1])

    p("| 列 | 命中/总 | 命中率 | vs25% |")
    p("|----|--------|--------|-------|")
    for c, rate, h, t in col_ranked[:10]:
        lift = rate - 0.25
        sig = '★' if lift > 0.02 else ''
        p(f"| #{c+1} | {h}/{t} | {rate*100:.1f}% | {lift*100:+.1f}pp {sig} |")
    p()

    # Best 2-col and 3-col combos (from top12)
    top12 = [c for c, _, _, _ in col_ranked[:12]]
    best_2 = []
    for i in range(len(top12)):
        for j in range(i + 1, len(top12)):
            cols = [top12[i], top12[j]]
            h, t = 0, 0
            for di, date_str in enumerate(dates):
                actual = get_actual(df, target_cols, date_str)
                we = _load_we_matrix(date_str)
                if actual is None or we is None:
                    continue
                grid = np.zeros((9, 20), dtype=int)
                for qi, q in enumerate(QUANTILES):
                    if q in we:
                        for ci in range(20):
                            grid[qi, ci] = we[q][ci]
                prev_dates = [d for d in dates[:di] if d < date_str]
                yest = set()
                if prev_dates:
                    ya = get_actual(df, target_cols, prev_dates[-1])
                    if ya:
                        yest = set(ya)
                pool = set()
                for c in cols:
                    for r in range(9):
                        v = int(grid[r, c])
                        if 1 <= v <= 80 and v not in yest:
                            pool.add(v)
                t += len(pool)
                h += len(pool & set(actual))
            if t > 0:
                best_2.append((cols, h / t, h, t))
    best_2.sort(key=lambda x: -x[1])

    p("**去重+D-1 列对Top5:**")
    p()
    p("| 列对 | 命中/总 | 命中率 | vs25% |")
    p("|------|--------|--------|-------|")
    for cols, rate, h, t in best_2[:5]:
        lift = rate - 0.25
        names = '+'.join(f'#{c+1}' for c in sorted(cols))
        p(f"| {names} | {h}/{t} | {rate*100:.1f}% | {lift*100:+.1f}pp |")
    p()

    # Today's dedup+D-1 pool
    we_today = _load_we_matrix(target_date)
    if we_today:
        grid_today = np.zeros((9, 20), dtype=int)
        for qi, q in enumerate(QUANTILES):
            if q in we_today:
                for ci in range(20):
                    grid_today[qi, ci] = we_today[q][ci]
        # Yesterday actual
        prev_dates = sorted(d for d in dates if d < target_date)
        yest = set()
        if prev_dates:
            ya = get_actual(df, target_cols, prev_dates[-1])
            if ya:
                yest = set(ya)
        seen = set()
        dedup_fresh = []
        for r in range(9):
            for c in range(20):
                v = int(grid_today[r, c])
                if 1 <= v <= 80 and v not in seen and v not in yest:
                    seen.add(v)
                    dedup_fresh.append(v)
        dedup_fresh.sort()
        p(f"**今日去重+D-1号码池 ({len(dedup_fresh)}个)**: {', '.join(f'{n:02d}' for n in dedup_fresh)}")
        p()


def _show_density_strategy_s5(p, target_date: str, df, target_cols) -> list[int] | None:
    """
    E14密度策略S5c: Fixed18 + Hot2排除 + D-2新鲜度
    v6.4.0: D-2→D-1 (E16c: D-1=27.95% p=0.002 > D-2=27.55%, +0.4pp)
    """
    from Tools.we_grid_picker import _load_we_matrix, QUANTILES, WE_FIXED_10_CELLS

    we = _load_we_matrix(target_date)
    if we is None:
        return None

    # 需要前3天数据
    pred_dates = sorted(
        d.name for d in PRED_DIR.iterdir()
        if d.is_dir() and d.name.startswith('2') and d.name < target_date
        and (d / 'predictions.csv').exists()
    )

    # 前1天actual (D-1 freshness, v6.4.0: D-2→D-1, E16c=27.95% p=0.002)
    recent_actuals = set()
    for prev_date in pred_dates[-1:]:
        actual = get_actual(df, target_cols, prev_date)
        if actual:
            recent_actuals |= set(actual)

    # 前2天hit_matrix (Hot2 exclusion)
    prev_hit_matrices = []
    for prev_date in pred_dates[-2:]:
        prev_we = _load_we_matrix(prev_date)
        prev_actual = get_actual(df, target_cols, prev_date)
        if prev_we and prev_actual:
            hit_mat = {}
            for qi, q in enumerate(QUANTILES):
                if q in prev_we:
                    for ci in range(20):
                        hit_mat[(qi, ci)] = prev_we[q][ci] in prev_actual
            prev_hit_matrices.append(hit_mat)

    # 选号: Fixed18 + Hot2排除 + D-1新鲜度 (v6.4.0)
    selected = []
    excluded_hot = []
    excluded_stale = []
    for qi, ci in WE_FIXED_10_CELLS:
        q = QUANTILES[qi]
        if q not in we:
            continue
        val = int(round(max(1, min(80, we[q][ci]))))

        # Hot2 exclusion: 前2天都命中 → 排除
        if len(prev_hit_matrices) >= 2:
            hot2 = all(hm.get((qi, ci), False) for hm in prev_hit_matrices)
            if hot2:
                excluded_hot.append((qi, ci, val))
                continue

        # D-1 freshness: 号码在前1天已开出 → 排除 (v6.4.0)
        if val in recent_actuals:
            excluded_stale.append((qi, ci, val))
            continue

        selected.append((qi, ci, val))

    sel_nums = sorted(set(v for _, _, v in selected))

    p("### E14密度策略S5c (Fixed18 + Hot2排除 + D-1新鲜度)")
    p()
    p("> v6.4.0: D-1新鲜度 | E16c: 27.95% p=0.002 | avg 8.7 pool")
    p()
    if sel_nums:
        p(f"**S5入选 ({len(sel_nums)}个)**: {', '.join(f'{n:02d}' for n in sel_nums)}")
    else:
        p("**S5入选**: (无 — 全部被过滤)")
    if excluded_hot:
        hot_vals = sorted(set(v for _, _, v in excluded_hot))
        p(f"Hot2排除 ({len(excluded_hot)}格子): ~~{', '.join(f'{v:02d}' for v in hot_vals)}~~ (连热2天, 下一天=21.6%)")
    if excluded_stale:
        stale_vals = sorted(set(v for _, _, v in excluded_stale))
        p(f"D-1排除 ({len(excluded_stale)}格子): ~~{', '.join(f'{v:02d}' for v in stale_vals)}~~ (前1天已开出)")
    if not excluded_hot and not excluded_stale:
        p("(今日无排除 — 全部保留)")
    p()

    return sel_nums


# ============================================================
# 报告生成
# ============================================================

def generate_report(target_date, save=True):
    """生成准确率优先日报"""
    df, target_cols = load_data()
    train_df = df[df['date'] < target_date]

    pred_raw = load_predictions_raw(target_date)
    if pred_raw is None:
        print(f"ERROR: No predictions.csv for {target_date}")
        return None

    # v4.3.0: 传train_df确保不可能泄露未来数据(鲁棒性)
    sr = hybrid_scoring(pred_raw, train_df, target_cols, target_date)
    sel = select_accuracy_first(sr)
    stat_raw = sr['stat_raw']

    report_lines = []

    def p(line=''):
        report_lines.append(line)
        print(line)

    p(f"# KL8 准确率优先日报 {ENGINE_VERSION} — {target_date}")
    p()
    p(f"**Engine**: {ENGINE_NAME} {ENGINE_VERSION} (纯校准信号100%, Occam's Razor)")
    p(f"**Data**: {len(train_df)} 期 | **Models**: {len(pred_raw)} 个")
    p(f"**核心**: 准确率优先，能找几个是几个，不强求凑数")
    p()

    # v6.6.0: 今日置信等级
    _cm_today = sr['cm_signals'].get('CM_q0.6_ge8', set())
    _has_cm = bool(_cm_today)
    _has_wc = any('q0.6_ge7' in label for n_hits in sr['signal_hits'].values()
                   for label, _ in n_hits)
    if _has_cm:
        _conf_label = "★★ 强推荐日"
        _conf_desc = "CM_q0.6_ge8触发 (回测35.5%精度, 仅21%天出现)"
    elif _has_wc:
        _conf_label = "★ 中推荐日"
        _conf_desc = "WC_q0.6_ge7触发 (回测30%精度)"
    else:
        _conf_label = "○ 常规日"
        _conf_desc = "无强信号触发 (回测29%精度)"
    p(f"**今日置信**: {_conf_label} — {_conf_desc}")
    p()
    p("---")
    p()

    # Section 1: 统计画像
    p("## 1. 下期统计画像")
    p()
    last_draw = stat_raw.get('last_draw', [])
    p(f"上期开奖: {last_draw}")
    p(f"上期和值: {stat_raw.get('last_sum', 0):.0f} (30期均值: {stat_raw.get('sum_mean', 0):.0f}, Z={stat_raw.get('sum_z', 0):.1f}σ)")
    zm = stat_raw.get('zone_means', [5, 5, 5, 5])
    zl = stat_raw.get('zone_last', [5, 5, 5, 5])
    p(f"分区均值: [{zm[0]:.1f}, {zm[1]:.1f}, {zm[2]:.1f}, {zm[3]:.1f}]")
    p(f"上期分区: [{zl[0]}, {zl[1]}, {zl[2]}, {zl[3]}]")
    for z in range(4):
        deficit = zm[z] - zl[z]
        lo, hi = z * 20 + 1, (z + 1) * 20
        tag = '**DEFICIT**' if deficit > 1.0 else 'EXCESS' if deficit < -1.0 else 'NORMAL'
        p(f"  Z{z+1}({lo}-{hi}): {tag} (deficit={deficit:+.1f})")
    p(f"奇偶: 上期{stat_raw.get('last_odd', 10)}奇 (均值{stat_raw.get('mean_odd', 10):.1f})")
    p()

    # Section 2: 校准信号
    p("## 2. 核心校准信号")
    p()
    cm = sr['cm_signals']
    top_sigs = [
        ('CM_q0.8_ge7', 34.7), ('CM_q0.8_ge6', 32.4),
        ('CM_qmean_ge7', 32.7), ('CM_q0.5_ge7', 31.7),
    ]
    p("| 信号 | 校准命中率 | 今日号码 |")
    p("|------|-----------|---------|")
    for sig, cal in top_sigs:
        nums = cm.get(sig, set())
        p(f"| {sig} | **{cal:.1f}%** | {sorted(nums) if nums else '(空)'} |")

    # 负信号
    p()
    p("**负信号 (应回避):**")
    neg_sigs = [('CM_q0.7_ge7', 17.8), ('CM_q0.1_ge7', 20.9)]
    for sig, cal in neg_sigs:
        nums = cm.get(sig, set())
        if nums:
            p(f"- {sig} [{cal:.1f}%] AVOID: {sorted(nums)}")

    # 遗漏
    p()
    overdue = stat_raw.get('overdue', {})
    overdue_top = sorted(overdue.items(), key=lambda x: -x[1])[:10]
    overdue_top = [(n, g) for n, g in overdue_top if g >= 5]
    if overdue_top:
        p(f"**遗漏号**: {', '.join(f'#{n}({g}期)' for n, g in overdue_top[:8])}")
    p()

    # Section 3: 准确率优先选号
    p("---")
    p()
    p("## 3. 准确率优先选号")
    p()

    # v4.6.0: S★级(Ultra-S) — 最高置信
    s_star = sel.get('S_star', [])
    s_regular = sel.get('S_regular', [])
    conv_map = sr.get('convergence', {})
    q_slopes_map = sr.get('q_slopes', {})
    _fd = sr.get('first_day_nums', set())  # v6.5.0: 首日新进号码

    import numpy as np
    all_conv_vals = [conv_map.get(i, 0) for i in range(1, 81)]
    conv_q40_val = np.percentile(all_conv_vals, 40) if all_conv_vals else 0
    overdue_map = sr.get('stat_raw', {}).get('overdue', {})

    # S★级 + S★+级
    s_star_supp = sel.get('S_star_supplement', [])
    s_star_plus_nums = sorted(
        set(n for n, _, _, _ in s_star) | set(n for n, _, _, _ in s_star_supp))

    pred_stab = sr.get('pred_stability', {})
    sweet_count = sum(1 for n in s_star_plus_nums if 20 <= pred_stab.get(n, 0) <= 29)

    if s_star or s_star_supp:
        p(f"### S★级 (Ultra-S): 最高确信 — {len(s_star)}个号码")
        p(f"> S★ = S级 ∩ (低收敛 OR 负斜率) ∩ 非遗漏 → 回测**42.2%**, p<0.00001***")
        p()
        # v4.7.0: 获取投票/动量注解
        vote_ann = sel.get('vote_annotations', {})
        if s_star:
            p("| 号码 | 综合分 | 校准分 | 确认维度 | 收敛度 | 斜率 | 稳定度 | 投票 | 动量 | 触发条件 |")
            p("|------|--------|--------|---------|--------|------|--------|------|------|---------|")
            for n, f_score, c_score, conf in s_star:
                cv = conv_map.get(n, 0)
                sl = q_slopes_map.get(n, 0)
                stab = pred_stab.get(n, 0)
                reason = []
                if cv <= conv_q40_val:
                    reason.append('低收敛')
                if sl < 0:
                    reason.append('负斜率')
                sweet_tag = '**甜蜜区**' if 20 <= stab <= 29 else ''
                # v4.7.0: 投票和动量标记
                ann = vote_ann.get(n, {})
                votes = ann.get('votes', stab)
                delta_val = ann.get('delta', 0)
                hv_tag = '**HV**' if ann.get('high_vote') else ''
                momentum_tag = '**逆势**' if ann.get('contrarian') else '上升' if ann.get('rising') else ''
                p(f"| **{n}** | {f_score:.1f} | {c_score:.1f} | {conf}/4 | {cv:.1f} | {sl:+d} | {stab} {sweet_tag} | {votes} {hv_tag} | {delta_val:+.0f} {momentum_tag} | {', '.join(reason)} |")
            p()

        if s_star_supp:
            p(f"### S★补充 (triple∩Top-5, 非S★) — {len(s_star_supp)}个号码")
            for n, f_score, c_score, conf in s_star_supp:
                stab = pred_stab.get(n, 0)
                sweet_tag = ' **甜蜜区**' if 20 <= stab <= 29 else ''
                ann = vote_ann.get(n, {})
                hv_tag = ' **HV**' if ann.get('high_vote') else ''
                mom_tag = ' **逆势**' if ann.get('contrarian') else ''
                p(f"- **#{n}** 综合={f_score:.1f} 校准={c_score:.1f} [{conf}维] 稳定度={stab}{sweet_tag}{hv_tag}{mom_tag}")
            p()

        p(f"**S★+级 [{len(s_star_plus_nums)}个]**: {s_star_plus_nums}")
        p(f"> S★+ = S★ ∪ (triple∩Top-5) → 回测**42.0%**, 覆盖89%")
        p()

        # v4.6.2: 日信心指标 — 池大小 + 稳定度甜蜜区
        # v4.8.0: 增强Pool信心标注
        pool_sz = len(s_star_plus_nums)
        if pool_sz >= 2 and sweet_count > 0:
            p(f"**今日信心: ★极高 (池={pool_sz}≥2, 甜蜜区={sweet_count}个)** — Pool≥2∩Stab[20-29]: **50.5%**, WF: 51.9%→49.1%")
        elif pool_sz >= 3:
            p(f"**今日信心: ★高 (Pool≥3→45.9%)** — 回测池≥3: **45.9%**, WF: 47.7%→44.1%, p<0.000001***")
        elif pool_sz >= 2:
            p(f"**今日信心: 中 (池={pool_sz})** — 回测池=2: 38.1%, WF稳定")
        elif pool_sz == 1:
            p(f"**今日信心: 低置信日 (仍然部署, Pool=1命中率25.0%=随机基线)**")
            p(f"> v4.9.2验证: Pool=1排除后S★+精度44.2%→52.3%(+8pp)")
            p(f"> 低置信日预测仅供参考, 不纳入精度评估")
        p()

        # v4.9.0: 全miss风险评估 (基于Tier 1C logistic模型, AUC=0.859)
        # 关键因子: pool_size(+), sweet_count(+) → miss↓; weekend(+) → miss↑
        miss_risk_factors = []
        if pool_sz <= 1:
            miss_risk_factors.append('Pool≤1')
        if sweet_count == 0:
            miss_risk_factors.append('无甜蜜区号码')
        dt_report = datetime.strptime(target_date, '%Y-%m-%d')
        if dt_report.weekday() >= 5:
            miss_risk_factors.append('周末')
        if miss_risk_factors:
            p(f"**⚠️ 全miss风险因子**: {', '.join(miss_risk_factors)} "
              f"*(回测: 高风险天miss率58% vs 低风险天21%, AUC=0.859)*")
            p()

        # v4.7.0→v4.8.0: S★+ HighVote/逆势坚挺/WE激增标记 (HV升级为排序)
        hv_nums = sel.get('S_star_hv', [])  # v4.8.0: 使用select返回的HV集合
        fall_nums = [n for n in s_star_plus_nums if vote_ann.get(n, {}).get('contrarian')]
        we_surge_nums = [n for n in s_star_plus_nums if vote_ann.get(n, {}).get('we_surge')]
        if hv_nums:
            p(f"**S★+HV(≥25票) [{len(hv_nums)}个]**: {sorted(hv_nums)} *(回测46.4%, +4.4pp vs S★+)*")
        if fall_nums:
            p(f"**逆势坚挺(falling) [{len(fall_nums)}个]**: {sorted(fall_nums)} *(S★++fall回测60.0%, n=30, 跟踪中)*")
        if we_surge_nums:
            p(f"**WE分位激增(Δ≥+3) [{len(we_surge_nums)}个]**: {sorted(we_surge_nums)} *(独有信号46.2%, p=0.003, 跟踪中)*")
        # v6.9.0: 跨族共识Top-5 (cfm_top5) 已退役 — 40天前向 22.7% < 25% 基线
        if hv_nums or fall_nums or we_surge_nums:
            p()

        # v4.6.3: S★+sweet — 甜蜜区精选
        s_star_sweet = sel.get('S_star_sweet', [])
        if s_star_sweet:
            p(f"### S★+甜蜜区精选 [{len(s_star_sweet)}个]: {s_star_sweet}")
            p(f"> S★+ ∩ 稳定度[20-29] → 回测**46.6%**, Pool≥2时**50.5%** — 最高精度策略")
            p()

    if s_regular:
        p(f"### S级 (常规): {TIER_RULES['S']['label']} — {len(s_regular)}个号码")
        p(f"> S常规回测: 29.1% (接近基线, 谨慎使用)")
        p()
        for n, f_score, c_score, conf in s_regular:
            stat_d = sr['stat_details'].get(n, [])
            fd_tag = " **NEW**" if n in _fd else ""
            p(f"- #{n} 综合={f_score:.1f} 校准={c_score:.1f} [{conf}维] {' '.join(stat_d)}{fd_tag}")
        p()

    if not s_star and not s_regular:
        p(f"### S级: {TIER_RULES['S']['label']} ({describe_tier_rule('S')}) — 0个号码")
        p("(今日无S级号码 — 模型分歧较大)")
        p()

    # v4.5.0: 三层过滤补充
    s_filter = sel.get('S_filter', [])
    if s_filter:
        p(f"### 三层过滤补充 (cal≥Q75+conv≤Q40+delta≥Q70 ∩ Top-20) — {len(s_filter)}个号码")
        for n, f_score, c_score, conf in s_filter:
            stat_d = sr['stat_details'].get(n, [])
            p(f"- **#{n}** 综合={f_score:.1f} 校准={c_score:.1f} [{conf}维] {' '.join(stat_d)}")
        p()
        s_plus = sorted(set(n for n, _, _, _ in sel['S']) | set(n for n, _, _, _ in s_filter))
        p(f"**S+级 (S∪过滤) [{len(s_plus)}个]**: {s_plus}")
        p()

    p(f"### A级: {TIER_RULES['A']['label']} ({describe_tier_rule('A')}) — {len(sel['A'])}个号码")
    if sel['A']:
        for n, f_score, c_score, conf in sel['A']:
            stat_d = sr['stat_details'].get(n, [])
            fd_tag = " **NEW**" if n in _fd else ""
            p(f"- **#{n}** 综合={f_score:.1f} 校准={c_score:.1f} [{conf}维] {' '.join(stat_d)}{fd_tag}")
    else:
        p("(今日无A级号码)")
    p()

    # Quantile profile + slope for S/S_filter/A numbers
    sa_nums_profile = [n for n, _, _, _ in sel['S'] + sel.get('S_filter', []) + sel['A']]
    if sa_nums_profile:
        profiles = compute_quantile_profile(pred_raw, sa_nums_profile)
        q_slopes = sr.get('q_slopes', {})
        p("### S/A级号码分位画像 (含分位斜率)")
        p()
        p("| 号码 | 总票数 | 峰值分位 | Spread | 斜率 | 画像评价 |")
        p("|------|--------|---------|--------|------|---------|")
        for n in sa_nums_profile:
            pf = profiles[n]
            slope = q_slopes.get(n, 0)
            slope_tag = '强正' if slope >= 3 else '正' if slope > 0 else '平' if slope == 0 else '负'
            tags = [t for t in [pf['vote_tag'], pf['peak_tag'], pf['spread_tag'], slope_tag] if t]
            tag_str = ', '.join(tags) if tags else '中性'
            p(f"| {n} | {pf['total_votes']} | {pf['peak_q']} | {pf['spread']} | {slope:+d} | {tag_str} |")
        p()
        p("> 甜蜜区=25-29票(27.1%), 峰值q0.3/q0.8最优, Spread≥6=28.9%, 斜率≥3=27.2%(+2.2pp)")
        p()

    p(f"### B级: 中确信 — {len(sel['B'])}个号码")
    if sel['B']:
        b_nums = sorted(n for n, _, _, _ in sel['B'])
        p(f"**{b_nums}**")
    p()

    # 综合排名
    p("### 综合概率排名")
    p(f"- **Top-5**: {sorted(n for n, _ in sel['all_sorted'][:5])}")
    p(f"- **Top-10**: {sorted(n for n, _ in sel['all_sorted'][:10])}")
    p(f"- **Top-15**: {sorted(n for n, _ in sel['all_sorted'][:15])}")
    p(f"- **Top-20**: {sorted(n for n, _ in sel['all_sorted'][:20])}")
    p(f"- **AVOID**: 已禁用 (v6.3.0, 原Cal≤P10排除~71/80号码, p=0.17不显著)")
    p()

    # Section 4: 单模型分解
    p("---")
    p()
    p("## 4. 单模型Top-5分解")
    p()
    for model in sorted(pred_raw.keys()):
        # 在加权共识中查看此模型的贡献
        weight = get_model_weight(model)
        # 从predictions中提取mean/q0.8的预测
        mean_nums = pred_raw[model].get('mean', {}).get('set', set())
        q8_nums = pred_raw[model].get('0.8', {}).get('set', set())
        p(f"- **{model[:30]}** [w={weight:.2f}] mean={sorted(mean_nums)[:5]}... q0.8={sorted(q8_nums)[:5]}...")
    p()

    # Section 5: 回测
    p("---")
    p()
    p("## 5. 历史回测验证")
    p()
    backtest_window = describe_backtest_window(df[['date']], periods=BACKTEST_WINDOW_PERIODS)
    p(
        f"回测窗口: 最近{backtest_window['periods']}期 "
        f"({backtest_window['start_date']} ~ {backtest_window['end_date']})"
        " | p值: 基于总命中数的精确超几何卷积上尾检验"
    )
    p()
    bt = backtest(df, target_cols, periods=BACKTEST_WINDOW_PERIODS)
    # Capture the summary to string
    import io
    old_stdout = sys.stdout
    sys.stdout = buffer = io.StringIO()
    print_backtest_results(bt)
    summary = buffer.getvalue()
    sys.stdout = old_stdout
    p("```")
    p(summary.strip())
    p("```")
    p()

    # Section 5.5: 信号健康度仪表板 + 连续命中 + CQ_RT_ge9监控
    from Tools.signal_health_monitor import (
        update_tracker as _shm_update,
        compute_all_signal_health as _shm_all_health,
        compute_signal_rolling_p as _shm_signal_p,
        format_health_dashboard as _shm_dashboard,
        format_health_json as _shm_json,
        backfill_tracker as _shm_backfill,
    )
    _tracker_path = PRED_DIR / "_signal_health_tracker.json"

    # 增量更新缓存 (首次运行时回填90天)
    _shm_update(target_date, df, target_cols, _tracker_path, PRED_DIR)
    _shm_backfill(df, target_cols, _tracker_path, PRED_DIR, periods=90)

    # 全信号健康度
    _signal_health = _shm_all_health(_tracker_path, window=60)

    p("---")
    p()
    p("## 5.5 信号健康度仪表板")
    p()
    for line in _shm_dashboard(_signal_health):
        p(line)
    p()

    # CQ_RT_ge9 监控
    _cq_rt_status = _shm_signal_p('CQ_RecursiveTabular_ge9', _tracker_path, window=60)
    _cq_rt_p = _cq_rt_status.get('p_value', 1.0)
    _cq_rt_downweighted = _cq_rt_p > 0.10
    if _cq_rt_downweighted:
        p(f"**⚠️ CQ_RT_ge9 60天p值={_cq_rt_p:.4f}>0.10, 已自动降权 2.8→0.5**")
    else:
        p(f"CQ_RT_ge9 60天p值={_cq_rt_p:.4f}, 状态={_cq_rt_status.get('status', '?')} — 权重维持+2.8")
    p()

    # ---- v6.8.0: 历史声称 vs 前向实测 漂移表 ----
    p("### 5.5b 历史声称 vs 前向实测 (漂移监督)")
    p()
    p("| 指标 | 历史声称 | 前向实测 | Δ | 状态 |")
    p("|------|---------|----------|---|------|")
    # signal drifts (from _signal_health dict)
    _claim = {
        'CM_q0.6_ge8': 45.3,
        'CQ_RecursiveTabular_ge9': 31.4,
        'CQ_RecursiveTabular_ge8': 30.7,
        'WC_q0.6_ge7': 32.7,
        'OVERDUE_ge8': 26.4,
    }
    for _k, _c in _claim.items():
        _s = _shm_signal_p(_k, _tracker_path, window=30)
        _prec = _s.get('precision', 0.0) * 100
        _n = _s.get('active_days', 0)
        if _n == 0:
            _row = f"| {_k} | {_c:.1f}% | n=0 未活跃 | — | idle |"
        else:
            _d = _prec - _c
            _mark = '✓' if abs(_d) < 5 else ('⚠' if _d < -5 else '↑')
            _row = f"| {_k} | {_c:.1f}% | {_prec:.1f}% (n={_n}, 30天) | {_d:+.1f}pp | {_mark} |"
        p(_row)
    # retired signals (manual note since cfm no longer in tracker)
    p("| cfm_top5/top10 [RETIRED v6.8.0] | 30.7% | 22.7%/22.3% (40天实测) | -8.0pp | ✗ 已退役 |")
    p("| E18 3中3 A~H union [RETIRED v6.9.0] | 45.3% | 13.0% (3/23前向) | -32.3pp | ✗ 已从日报删除 |")
    p("| tier_B | ~27% | 24.0% (40天) | -3.0pp | ⚠ 跌破基线 |")
    p()
    p("> **解读**: Δ ≥ -5pp = 稳定 (✓). -5 ~ -10pp = 观察 (⚠). < -10pp = 失效 (✗, 考虑退役).")
    p("> 本表自动从 `_signal_health_tracker.json` 近30天窗口计算, 历史声称锁定为 201/212 天回测结果.")
    p()


    # 连续命中streak (Phase 2)
    _hit_streak = compute_hit_streak(target_date, df, target_cols, strategy='top5')
    if _hit_streak >= 3:
        p(f"## 🔥 高置信日 — 连续命中 {_hit_streak} 天")
        p()
        p(f"> Top-5连续{_hit_streak}天超过25%基线, 用户可自行决定加仓")
        p()
    elif _hit_streak > 0:
        p(f"连续命中: {_hit_streak}天 (≥3天标记为高置信日)")
        p()

    # Section 6: 前日预测验证
    p("---")
    p()
    verify_date, verify_data, verify_actual = verify_yesterday(df, target_cols, target_date)
    if verify_date and verify_data and verify_actual:
        p(f"## 6. 前日预测验证 ({verify_date})")
        p()
        p(f"实际开奖: {sorted(verify_actual)}")
        p()
        p("| 策略 | 预测 | 命中 | 精度 | 评价 |")
        p("|------|------|------|------|------|")
        for strategy, key in [('S级', 'tier_S'), ('A级', 'tier_A'), ('Top-5', 'top5'), ('Top-10', 'top10'), ('Top-20', 'top20')]:
            nums = verify_data.get(key, [])
            if not nums:
                continue
            num_set = set(nums)
            hits = verify_actual & num_set
            prec = len(hits) / len(num_set) * 100 if num_set else 0
            eval_str = '出色' if prec >= 35 else '符合预期' if prec >= 28 else '基线' if prec >= 24 else '偏低'
            p(f"| {strategy} | {len(nums)}个 | {len(hits)}({sorted(hits) if hits else '-'}) | {prec:.1f}% | {eval_str} |")
        # AVOID verification
        avoid_nums = verify_data.get('avoid', [])
        if avoid_nums:
            avoid_set = set(avoid_nums)
            avoid_hits = verify_actual & avoid_set
            p(f"| AVOID | {len(avoid_nums)}个 | {len(avoid_hits)}个误判 | {len(avoid_hits)/len(avoid_set)*100:.0f}%失败 | {'需保守' if len(avoid_hits) >= 4 else '可接受'} |")
        # v6.9.0: A~H 八组 + 4A/4B / 选5 / 选6 验证 已移除 (E18 退役, 前向 13% ≈ 随机)
        from Tools.we_grid_picker import pick_pool_topN as _pptn, pick_we_fixed10 as _pwf
        we10v = _pwf(verify_date)
        if we10v:
            we10v_nums = set(a['number'] for a in we10v)
            we10v_hits = we10v_nums & verify_actual
            p(f"| WE固定10 | 10个 | {len(we10v_hits)}/10 | {len(we10v_hits)/10*100:.0f}% | 10中{len(we10v_hits)} |")
        p10v = _pptn(verify_date, N=10)
        if p10v:
            p10v_nums = set(a['number'] for a in p10v)
            p10v_hits = p10v_nums & verify_actual
            p(f"| Pool-20→10 | 10个 | {len(p10v_hits)}/10 | {len(p10v_hits)/10*100:.0f}% | 10中{len(p10v_hits)} |")
        # v6.10.0+ 位置模板 + calibrated_combo 前日验证 (E48/E49/E51)
        for _label, _key, _N in [('位置模板池 P=25 选10', 'position_templates', 10),
                                  ('位置模板池 P=25 选9', 'position_templates_9', 9),
                                  ('Calibrated_combo P=25 选10', 'calibrated_combo', 10),
                                  ('Calibrated_combo P=25 选9 ★★★', 'calibrated_combo_n9', 9)]:
            _prev_t = verify_data.get(_key, [])
            if not _prev_t:
                continue
            _max_h = 0; _n_full = 0; _hd = {}
            for g in _prev_t:
                nums = set(g.get('numbers', []))
                if not nums:
                    continue
                h = len(nums & verify_actual)
                _max_h = max(_max_h, h)
                _hd[h] = _hd.get(h, 0) + 1
                if h == len(nums):
                    _n_full += 1
            _dist = ', '.join(f"{k}:{v}" for k, v in sorted(_hd.items(), reverse=True) if v > 0)
            p(f"| {_label} | {len(_prev_t)} 组×{_N} | max={_max_h} | {_dist} | "
              f"{'全中!' if _n_full > 0 else f'≥{_max_h}/{_N}'} |")
        # Grid Picks 验证
        verify_grid = verify_data.get('grid_picks', {})
        vg10 = verify_grid.get('grid_10', [])
        vg20 = verify_grid.get('grid_20', [])
        if vg10:
            g10_hits = set(vg10) & verify_actual
            g20_hits = set(vg20) & verify_actual if vg20 else set()
            p(f"| Grid-10 | {len(vg10)}个 | {len(g10_hits)}({sorted(g10_hits) if g10_hits else '-'}) | {len(g10_hits)/len(vg10)*100:.1f}% | {'出色' if len(g10_hits)/len(vg10)>=0.35 else '符合预期' if len(g10_hits)/len(vg10)>=0.28 else '基线'} |")
            if vg20:
                p(f"| Grid-20 | {len(vg20)}个 | {len(g20_hits)}({sorted(g20_hits) if g20_hits else '-'}) | {len(g20_hits)/len(vg20)*100:.1f}% | {'出色' if len(g20_hits)/len(vg20)>=0.35 else '符合预期' if len(g20_hits)/len(vg20)>=0.28 else '基线'} |")
        p()
        # Grid 矩阵验证 (前日)
        if vg20:
            from Tools.we_grid_picker import render_matrix_markdown
            matrix_md = render_matrix_markdown(verify_date, actual_nums=verify_actual, picked_nums=set(vg20))
            if matrix_md:
                p("### 前日 Grid 矩阵验证")
                p()
                p(matrix_md)
                p()
    else:
        p("## 6. 前日预测验证")
        p()
        p("(无可验证的前日数据)")
        p()

    # Section 7: 日间变动信号 (从hybrid_scoring结果中获取, 不再重复计算)
    delta_scores = sr.get('delta', {})
    prev_date = sr.get('delta_prev_date')
    if delta_scores and prev_date:
        p("---")
        p()
        p(f"## 7. 日间分位变动信号 ({prev_date} → {target_date})")
        p()
        p("回测验证: Delta Top-8精度30.0%, p=0.0004(***) — 独立有效信号")
        p()

        # Cross-validate S/A numbers with delta
        sa_nums = set(n for n, _, _, _ in sel['S'] + sel['A'])
        if sa_nums:
            p("### S/A级号码日间变动交叉验证")
            p()
            p("| 号码 | 级别 | Delta分 | 信号方向 | 建议 |")
            p("|------|------|---------|---------|------|")
            for n, f_score, c_score, conf in sel['S']:
                d = delta_scores.get(n, 0)
                direction = "正向" if d > 0 else "负向" if d < 0 else "中性"
                advice = "优先" if d > 2 else "正常" if d >= 0 else "**警惕**"
                p(f"| **{n}** | S | {d:+.1f} | {direction} | {advice} |")
            for n, f_score, c_score, conf in sel['A']:
                d = delta_scores.get(n, 0)
                direction = "正向" if d > 0 else "负向" if d < 0 else "中性"
                advice = "优先" if d > 2 else "正常" if d >= 0 else "**警惕**"
                p(f"| **{n}** | A | {d:+.1f} | {direction} | {advice} |")
            p()

        # Top delta numbers not in engine selection
        sorted_delta = sorted(delta_scores.items(), key=lambda x: -x[1])
        top10_engine = set(n for n, _ in sel['all_sorted'][:10])
        delta_only = [(n, s) for n, s in sorted_delta[:10] if n not in top10_engine and s > 3]
        if delta_only:
            p("### Delta强信号但引擎未选(补充参考)")
            p()
            # v4.8.0: 标注未选原因
            cal_scores = sr['calibrated']
            all_cal_vals = sorted(cal_scores.get(n, 0) for n in range(1, 81))
            report_cal_p10 = np.percentile(all_cal_vals, 10)
            report_confirms = sr['confirmations']
            for n, s in delta_only[:5]:
                reasons = []
                if n in set(sel.get('avoid', [])):
                    reasons.append('在AVOID列表')
                elif cal_scores.get(n, 0) <= report_cal_p10:
                    reasons.append(f'校准分低(Cal≤P10)')
                elif report_confirms.get(n, 0) < 2:
                    reasons.append(f'确认维度不足({report_confirms.get(n, 0)}/4)')
                else:
                    reasons.append(f'综合排名>{10}')
                reason_str = f" — 未选原因: {', '.join(reasons)}" if reasons else ""
                p(f"- **#{n}** Delta={s:+.1f}{reason_str}")
            p()
    else:
        p("---")
        p()
        p("## 7. 日间分位变动信号")
        p()
        p("(无前日预测数据，无法计算日间变动)")
        p()

    # Section 8: 关键研究结论 (来自findings.md + INSIGHTS)
    p("---")
    p()
    p("## 8. 关键研究结论与风险提示")
    p()
    p("**已验证有效** (来自100期回测):")
    p("- q0.8是最强分位数; 跨模型高门槛共识(≥6-7模型)是最强正信号")
    p("- 日间共识变动是独立有效信号(Delta Top-8: 30%, p=0.0004)")
    p("- 总票数甜蜜区25-29票(27.1%); Spread≥6=28.9%")
    p("- S级精度34.1%, 小池精选 >> 大池撒网")
    p()
    p("**已证伪/应避免:**")
    p("- 9模型全覆盖共识=25%(等同随机)")
    p("- 热号追涨(HOT_ge4=23.7%, 负信号)")
    p("- CM_q0.7_ge7=17.8%(强负信号)")
    p("- IQR收敛单独无效(23%); 逆向策略无效(23.4%)")
    p("- Gap/overdue无预测力(全桶24.6-25.3%, p=0.60)")
    p("- 配对共现/季节趋势/zone漂移 = 全部随机")
    p("- AVOID已禁用(v6.3.0): 原Cal≤P10排除~71/80号码, p=0.17不显著, 阻塞正信号")
    p()
    p("**风险提示:**")
    p("- 偏差幅度仅5-10pp, 单次仍高度不确定")
    p("- S级日均3.4个号码, 约50%概率单日完全未命中")
    p("- 回测不等于实盘, 存在过拟合风险")
    p("- 仅供分析参考, 不构成投注建议")
    dt_report = datetime.strptime(target_date, '%Y-%m-%d')
    if dt_report.weekday() >= 5:
        p("- **⚠️ 周末注意**: 回测显示周末S★+命中率(27.2%)低于工作日(35.6%), 请提高警惕")
    p()

    # Section 9: 方法论
    p("---")
    p()
    p("## 9. 方法论")
    p()
    p("1. **校准信号系统(40%)**: 9模型×10分位=90预测，提取跨模型共识(CM)和跨分位稳定性(CQ)信号，权重由历史回测校准")
    p("2. **加权模型共识(17%)**: 使用模型质量权重(DirectTabular>DeepAR)的投票加权")
    p("3. **分位收敛度(10%)**: 分析各模型各位置的IQR，IQR窄=高确信(仅评分层,不参与确认维度)")
    p("4. **增强统计(18%)**: 遗漏/多周期频率/分区Z-score/和值约束/尾号均衡/连号/跟随/AC值(v4.4.0移除有害odd_even和无效DOW)")
    p("5. **日间变动信号(15%)**: 跨模型共识日间变化(回测30%, p=0.0004), v4.4.0权重5%→15%(网格搜索最优)")
    p(f"6. **准确率优先选号**: S/A/B/C四级(4维确认:校准+共识+Delta+统计)，S级要求{describe_tier_rule('S')}，A级要求{describe_tier_rule('A')}")
    p("7. **分位斜率信号**: q0.1→q0.8投票斜率(slope≥3=27.2%+2.2pp), 作为S/A级排序tie-breaker")
    p("8. **负信号过滤**: CM_q0.7_ge7(-7.2pp)等强负信号排除; AVOID已禁用(v6.3.0, 原P10排除无效)")
    p("9. **统计验证**: 回测同时报告覆盖率(Active/Eligible)与基于总命中数的精确上尾p值")
    p()
    p("> 详细研究分析见: findings.md, KL8_QUANTILE_SYSTEM_INSIGHTS.md")
    p()

    # Section 10: Conformal置信分析 (arXiv方法迁移, v4.8.1)
    p("---")
    p()
    p("## 10. Conformal置信分析")
    p()
    p("基于100天回测的Conformal Prediction统计保证 (arXiv:2602.18045启发):")
    p()
    p("| 策略 | 命中率 | 95% Bootstrap CI | 覆盖率 | 日均池 |")
    p("|------|--------|-----------------|--------|--------|")
    p("| S★+sweet | 48.1% | [36.0%, 54.4%] | 80% | 1.6 |")
    p("| S★+HV | 46.2% | [31.1%, 53.8%] | 63% | 1.4 |")
    p("| S★+ | 42.4% | [35.6%, 48.9%] | 89% | 2.3 |")
    p()
    p("**池大小vs命中率** (Conformal校准):")
    p("- Pool=1: 22.6% (≈随机, ⚠️不可信)")
    p("- Pool=2: **45.7%** (关键跃升点)")
    p("- Pool=3: 42.9%")
    p("- Pool≥4: **50.0%+**")
    p()
    p("**操作特性** (v4.9.0 Pool=1 defer后):")
    p("- 承诺频率: 58% (Pool≥2天) | defer率: 42%")
    p("- S★+精度: **45.9%** (原42.4%, +3.6pp)")
    p("- 全miss率: **16%** (原37%, -22pp)")
    p()
    p("**校准质量**: MACE=0.033 (良好, <0.05阈值)")
    p()
    p("**信号交互分析** (shapiq 2×2, v4.9.0):")
    p("- 最强协同: 校准×稳定度(+5.6%), 共识×统计(+5.0%), 校准×统计(+3.9%)")
    p("- 所有15对维度均为正向协同(无冗余) → 当前多层架构合理")
    p()
    p(f"> LOO消融确认CM_qmean_ge7/CM_q0.5_ge7为关键信号(Gate=1.0)")
    p(f"> 详细实验: Tools/engine_improvement_experiment.py, Tools/arxiv_methods_experiment.py")

    # Section 11: 稳定选号池 (v6.9.0: E18 A~H 八组已退役 — 23天前向 13.0% ≈ 随机 10.6%)
    p()
    p("## 11. 稳定选号池 (WE10 + Pool-20 + S5 + Formula)")
    p()
    from Tools.we_grid_picker import (render_matrix_markdown,
        pick_pool_topN, pick_we_fixed10)
    group_nums_dict = {}

    p("**WE/Pool 选号 (历史声称 + 前向稳定)**")
    p()
    we10 = pick_we_fixed10(target_date)
    if we10:
        we10_nums = sorted(pi['number'] for pi in we10)
        group_nums_dict['WE10'] = we10_nums
        p(f"- **WE固定10**: {', '.join(f'{n:02d}' for n in we10_nums)} → 10中7每34天, 10中5每8天")
    p10 = pick_pool_topN(target_date, N=10)
    if p10:
        p10_nums = sorted(pi['number'] for pi in p10)
        group_nums_dict['P10'] = p10_nums
        p(f"- **Pool-20→10**: {', '.join(f'{n:02d}' for n in p10_nums)} → 10中5每6天")
    p()
    # v6.2.0: WE固定18格子详情 + 公式V2/V3选号池
    _show_fixed_cells_and_formulas(p, target_date)
    # v6.6.0: 综合概率Top-20推荐
    _show_comprehensive_top20(p, target_date, df, target_cols, sr)
    # v6.6.0: 去重+D-1行列回测统计
    _show_dedup_d1_stats(p, target_date, df, target_cols)
    # v6.3.0: E14密度策略S5
    s5_nums = _show_density_strategy_s5(p, target_date, df, target_cols)
    if s5_nums:
        group_nums_dict['S5_density'] = s5_nums

    # WE 分位矩阵
    matrix_md = render_matrix_markdown(target_date)
    if matrix_md:
        p("### WE 分位矩阵 (9×20)")
        p()
        p(matrix_md)
        p()

    p("### 实测稳定的 2-号/3-号组合")
    p()
    p("| 策略 | 精度/密度 | 来源 |")
    p("|------|----------|------|")
    p("| S5c密度 D-1 | 27.95% (p=0.002) pool≈8.7 | E17/E23 walk-forward |")
    p("| q0.8∩top10列 | 26.7% pool≈7.4 | E23 dedup+D1 |")
    p("| CM_q0.6_ge8 | 50.0% (n=43, 稀有) | 111天全量审计 |")
    p()
    p("> v6.9.0 退役: E18 A~H 八组选3 / 选4/5/6 已从日报删除. 23 天前向 13.0% ≈ 随机基线 10.6%, 声称 45.3% 为 in-sample 最优分组搜索偏差.")
    p()

    # v6.10.0: E48 位置模板池 (Position Template Replay)
    # 洞见: 格子位置有局部持续性 — 最近 25 期模板 lift 3-6× (尾部保住)
    # 小样本警告 — 60 天内 1 次 8/9 命中主导 EV, 需 150+ 天验证
    p("### 位置模板池 P=25 (E48, 娱乐策略 ⚠)")
    p()
    from Tools.we_grid_picker import pick_position_templates as _pos_tpl
    _tpl_groups_10 = _pos_tpl(target_date, budget=25, N=10, df=df, target_cols=target_cols)
    _tpl_groups_9 = _pos_tpl(target_date, budget=25, N=9, df=df, target_cols=target_cols)

    def _render_tpl_block(groups, N, lift_note):
        if not groups:
            p(f"(选{N}: WE 矩阵不可用或过往模板不足)")
            p()
            return []
        p(f"#### 选{N} — 生成 {len(groups)} 组 × {N} 号码 {lift_note}")
        p()
        p(f"| # | 源期 | {N} 号码 |")
        p("|---|------|" + "-" * (N * 5) + "|")
        for i, g in enumerate(groups, 1):
            nums_str = ', '.join(f"{n:02d}" for n in g['numbers'])
            p(f"| {i:02d} | {g['source_date']} | {nums_str} |")
        p()
        all_nums = sorted({n for g in groups for n in g['numbers']})
        p(f"**并集池**: {len(all_nums)} 个号码 | {', '.join(f'{n:02d}' for n in all_nums)}")
        p()
        return [{'source_date': g['source_date'], 'numbers': g['numbers']} for g in groups]

    _tpl_export_10 = _render_tpl_block(_tpl_groups_10, 10, "(150天 lift 1.02×, 95%CI [0.44, 1.75])")
    _tpl_export_9 = _render_tpl_block(_tpl_groups_9, 9, "(150天 lift **1.70×**, 95%CI [0.62, 3.59] — 不显著 ⚠)")

    # E49+E50+E51 calibrated_combo (N=10 + N=9 with q0.6_ge8 baseline post-diversification)
    from Tools.we_grid_picker import pick_calibrated_combo as _pcc
    # E51 finding: post-diversification all thresholds converged → revert to q0.6_ge8
    _cc_groups = _pcc(target_date, budget=25, N=10, df=df, target_cols=target_cols,
                       cm_quantile="0.6", cm_threshold=8)
    _cc_groups_n9 = _pcc(target_date, budget=25, N=9, df=df, target_cols=target_cols,
                          cm_quantile="0.6", cm_threshold=8)
    _cc_export = []
    _cc_export_n9 = []
    if _cc_groups_n9:
        _cm_active_9 = sum(1 for g in _cc_groups_n9 if g.get('cm_count', 0) > 0)
        p(f"#### 选9 calibrated_combo q0.6_ge8 (E51 winner, lift **2.32×** ★★★) — {len(_cc_groups_n9)} 组 × 9")
        p()
        p(f"今日 CM 活跃组数 {_cm_active_9}/{len(_cc_groups_n9)}")
        p()
        p("| # | 源期 | CM | 9 号码 |")
        p("|---|------|-----|--------|")
        for i, g in enumerate(_cc_groups_n9, 1):
            cm_mark = '★' * min(g.get('cm_count', 0), 3) or '—'
            nums_str = ', '.join(f"{n:02d}" for n in g['numbers'])
            p(f"| {i:02d} | {g['source_date']} | {cm_mark} | {nums_str} |")
        p()
        all_nums_n9 = sorted({n for g in _cc_groups_n9 for n in g['numbers']})
        p(f"**并集池**: {len(all_nums_n9)} 个号码 | {', '.join(f'{n:02d}' for n in all_nums_n9)}")
        p()
        _cc_export_n9 = [{'source_date': g['source_date'], 'numbers': g['numbers'],
                          'cm_count': g.get('cm_count', 0)} for g in _cc_groups_n9]

    if _cc_groups:
        cm_active = sum(1 for g in _cc_groups if g.get('cm_count', 0) > 0)
        p(f"#### 选10 calibrated_combo q0.6_ge8 (E51 等价基线) — {len(_cc_groups)} 组 × 10 (lift 1.05×, tail 7.53×)")
        p()
        p(f"模板 ∪ CM_q0.6_ge8 信号 (今日 CM 活跃组数 {cm_active}/{len(_cc_groups)})")
        p()
        p("| # | 源期 | CM | 10 号码 |")
        p("|---|------|-----|--------|")
        for i, g in enumerate(_cc_groups, 1):
            cm_mark = '★' * min(g.get('cm_count', 0), 3) or '—'
            nums_str = ', '.join(f"{n:02d}" for n in g['numbers'])
            p(f"| {i:02d} | {g['source_date']} | {cm_mark} | {nums_str} |")
        p()
        all_nums_cc = sorted({n for g in _cc_groups for n in g['numbers']})
        p(f"**并集池**: {len(all_nums_cc)} 个号码 | {', '.join(f'{n:02d}' for n in all_nums_cc)}")
        p()
        _cc_export = [{'source_date': g['source_date'], 'numbers': g['numbers'],
                       'cm_count': g.get('cm_count', 0)} for g in _cc_groups]

    # v6.14.0: E53 Jackpot 组合池 (cell10 ∪ jack10)
    # 24 天回测: cell10 per-group tail lift 3.21× @≥7, jack10 3.92× @≥8;
    # 组合 150 组/天: P(≥7)=42% P(≥8)=8%. 与 LSTM 接近独立 (−0.06/+0.23).
    try:
        from Tools.jackpot_combo_tracker import render_markdown as _jc_md
        _jc_block = _jc_md(target_date)
        if _jc_block:
            p(_jc_block)
    except Exception as _jc_err:
        p(f"> (jackpot_combo_tracker error: {_jc_err})")
        p()

    # v6.15.0 (E54): 变长高概率号码池（跨 130 predictor 加权共识 + Monte Carlo null）
    # 18天回测: 严格池 precision 30.2% (CI [19.3%, 42.4%]), lift 1.21× vs 随机 25%
    # 池大小中位数 6; 高精度日 (≥40%) 3/18=17%. 与 N=9/10 cc 独立, 可并行追踪.
    try:
        hp_report = PRED_DIR / target_date / "high_prob_report.md"
        if hp_report.exists():
            hp_md = hp_report.read_text()
            # 去掉 h1 标题行, 保留其余内容作为子块
            hp_lines = hp_md.splitlines()
            if hp_lines and hp_lines[0].startswith("# "):
                hp_lines[0] = "### 🎯 高概率号码（变长, E54）"
            p("\n".join(hp_lines))
            p()
    except Exception as _hp_err:
        p(f"> (high_prob_picker error: {_hp_err})")
        p()

    if _tpl_export_10 or _tpl_export_9 or _cc_export or _cc_export_n9:
        p("> **E48b + E49 + E50 + E51 综合 (150 天 × 1000 bootstrap)**:")
        p("> - **🥇 N=9 calibrated_combo q0.6_ge8: lift 2.32×, CI [0.72, 4.78] (E51 winner ★★★)**")
        p("> - N=10 calibrated_combo (任意阈值 post-diversification): lift 1.05×, tail lift 7.53×")
        p("> - N=10 first: lift 1.02× (CI [0.44, 1.75]); N=9 first: lift 1.70× (CI [0.62, 3.59])")
        p("> - N=10 B=100/150 first: lift 0.70/0.63 显著负, 大预算有害")
        p("> - **🚨 月度漂移 (E51 D)**: chunk 2 (2025-12 ~ 2026-02 50天) 显著负 lift 0.39×, 策略非平稳")
        p("> - 信号融合 (E50 F2-F6, E51 C1-C2) 全部 < baseline; ensemble split 显著负")
        p("> - DOW: Sunday lift 2.36× (1 jackpot 主导), Tue/Wed/Thu/Fri/Sat 均显著 < 1")
        p("> - 多策略 (E49): freq_vote/recency/intersection lift 0.24-0.59 显著负 (摧毁多样性)")
        p("> ⚠ **diversification fix (2026-04-18)**: 修复后 q0.6/q0.7/q0.8 阈值差异消失, 一律 lift 1.05")
        p("> 🎯 **核心洞见**: KL8 71% 返奖率天花板; **N=9 calibrated_combo 是当前最强 (lift 2.32×)** 但 CI 宽")
        p("> 📦 **建议使用**: 选10 first ¥50 + 选9 first ¥50 + N=10 cc ¥50 + **N=9 cc ¥50 = ¥200/天**")
        p("> 📚 完整: `experiments/e48b_/e49_/e50_/e51_results/`")
        p()

    # 保留旧变量名做向后兼容
    _tpl_groups = _tpl_groups_10
    _tpl_export = _tpl_export_10

    # 保存
    if save:
        out_dir = PRED_DIR / target_date
        os.makedirs(out_dir, exist_ok=True)

        report_path = out_dir / "PRECISION_REPORT.md"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report_lines))

        # S+级 = S级 + 三层过滤补充
        s_plus_nums = sorted(set(n for n, _, _, _ in sel['S']) |
                             set(n for n, _, _, _ in sel.get('S_filter', [])))

        # v6.9.0: allhit tracker (A~H 八组) 已退役 — E18 声称 45.3% vs 前向 13%, ≈ 随机
        # 仅保留 WE10/P10/S5 作为"稳定选号池"追踪, 不再写入 A~H/4A/4B/5/6
        ah_tracker_path = PRED_DIR / "_allhit_tracker.json"
        ah_tracker = {}
        if ah_tracker_path.exists():
            with open(ah_tracker_path) as f:
                ah_tracker = json.load(f)

        today_groups = {}
        we10_t = pick_we_fixed10(target_date)
        if we10_t: today_groups['WE10'] = sorted(p['number'] for p in we10_t)
        p10_t = pick_pool_topN(target_date, N=10)
        if p10_t: today_groups['P10'] = sorted(p['number'] for p in p10_t)
        if s5_nums: today_groups['S5'] = s5_nums

        ah_tracker['pending'] = {'date': target_date, 'groups': today_groups}
        if 'start_date' not in ah_tracker:
            ah_tracker['start_date'] = target_date
        with open(ah_tracker_path, 'w') as f:
            json.dump(ah_tracker, f, indent=2, ensure_ascii=False)

        # 矩阵数据用于前日验证 (v6.9.0: today_groups 现仅含 WE10/P10/S5)
        from Tools.we_grid_picker import _load_we_matrix
        we_matrix_raw = _load_we_matrix(target_date)
        grid_picks_data = {
            'stable_groups': today_groups,
            'matrix': we_matrix_raw,
        }

        json_output = {
            'date': target_date,
            'engine': ENGINE_ID,
            'version': ENGINE_VERSION,
            # v4.8.0: 元数据增强
            'data_date': train_df['date'].max().strftime('%Y-%m-%d') if len(train_df) > 0 else None,
            'generated_at': datetime.now().strftime('%Y-%m-%dT%H:%M:%S'),
            'pool_size': len(s_star_plus_nums),
            'confidence_level': (
                'very_high' if len(s_star_plus_nums) >= 2 and sweet_count > 0
                else 'high' if len(s_star_plus_nums) >= 3
                else 'medium' if len(s_star_plus_nums) >= 2
                else 'low' if len(s_star_plus_nums) == 1
                else 'none'
            ),
            'pool1_defer': False,  # v6.1.0: 无条件部署, 永不defer
            'low_confidence_day': len(s_star_plus_nums) <= 1,  # 信息性标记
            'deployment_mode': DEPLOYMENT_MODE,
            'hit_streak': _hit_streak,
            'high_confidence_day': _hit_streak >= 3,
            'today_confidence': _conf_label,  # v6.6.0: ★★/★/○
            'cq_rt_ge9_status': {
                'p_60d': _cq_rt_p,
                'downweighted': _cq_rt_downweighted,
                'effective_weight': 0.5 if _cq_rt_downweighted else 2.8,
            },
            'signal_health': _shm_json(_signal_health),
            'miss_risk_factors': (
                [f for f in [
                    'Pool≤1' if len(s_star_plus_nums) <= 1 else None,
                    '无甜蜜区' if sweet_count == 0 else None,
                    '周末' if datetime.strptime(target_date, '%Y-%m-%d').weekday() >= 5 else None,
                ] if f is not None]
            ),
            'tier_S_star': sorted(n for n, _, _, _ in sel.get('S_star', [])),
            'tier_S_star_plus': sorted(
                set(n for n, _, _, _ in sel.get('S_star', [])) |
                set(n for n, _, _, _ in sel.get('S_star_supplement', []))),
            'tier_S_star_sweet': sel.get('S_star_sweet', []),
            'tier_S_star_hv': sel.get('S_star_hv', []),  # v4.8.0: S★+ ∩ votes≥25
            # cfm_top5/top10 已于 v6.8.0 退役 (40天前向 22.7% < 25% 基线)
            'tier_S_star_fall': sorted(n for n in (
                set(n for n, _, _, _ in sel.get('S_star', [])) |
                set(n for n, _, _, _ in sel.get('S_star_supplement', [])))
                if sel.get('vote_annotations', {}).get(n, {}).get('contrarian')),
            'tier_S': sorted(n for n, _, _, _ in sel['S']),
            'tier_S_plus': s_plus_nums,
            'tier_S_filter': sorted(n for n, _, _, _ in sel.get('S_filter', [])),
            'tier_A': sorted(n for n, _, _, _ in sel['A']),
            'tier_B': sorted(n for n, _, _, _ in sel['B']),
            'top5': sorted(n for n, _ in sel['all_sorted'][:5]),
            'top10': sorted(n for n, _ in sel['all_sorted'][:10]),
            'top20': sorted(n for n, _ in sel['all_sorted'][:20]),
            'avoid': sel['avoid'],
            'avoid_cal': sel.get('avoid_cal', sel['avoid']),
            'avoid_hv_falling': sel.get('avoid_hv_falling', []),
            'vote_annotations': {str(k): v for k, v in sel.get('vote_annotations', {}).items()},
            'grid_picks': grid_picks_data,
            # v6.10.0: E48 位置模板池 P=25 — 选10 + 选9 (娱乐策略, 尾部 lift 3-6× 但小样本)
            'position_templates': _tpl_export_10,
            'position_templates_9': _tpl_export_9,
            # v6.11.0: E49 calibrated_combo (P=25, N=10) — tail lift 7.32× ★
            'calibrated_combo': _cc_export,
            # v6.13.0: E51 N=9 calibrated_combo — lift 2.32× ★★★ winner
            'calibrated_combo_n9': _cc_export_n9,
            # v6.9.0: allhit / cross_model_allhit_* 已退役 (E18 A~H 八组前向 13% ≈ 随机)
            'tier_rules': {
                'S': describe_tier_rule('S'),
                'A': describe_tier_rule('A'),
            },
            'backtest_periods': BACKTEST_WINDOW_PERIODS,
            'backtest_start': backtest_window['start_date'],
            'backtest_end': backtest_window['end_date'],
        }
        # v6.14.0: E53 Jackpot 组合池 tracker (cell10 ∪ jack10, 150 组/天)
        try:
            from Tools.jackpot_combo_tracker import today_pool_info as _jc_pool, update_tracker as _jc_update
            json_output['jackpot_combo_pool'] = _jc_pool(target_date)
            json_output['jackpot_combo_history'] = _jc_update(target_date).get('summary', {})
        except Exception as _jc_e:
            json_output['jackpot_combo_error'] = str(_jc_e)

        # v6.15.0: E54 变长高概率号码池 (strict/moderate/Bonferroni)
        try:
            hp_json_path = out_dir / "high_prob_report.json"
            if hp_json_path.exists():
                with open(hp_json_path) as _hpf:
                    _hp_report = json.load(_hpf)
                json_output['high_prob_pool'] = {
                    'strict': _hp_report.get('strict', []),
                    'strict_bonferroni': _hp_report.get('strict_bonferroni', []),
                    'moderate': _hp_report.get('moderate', []),
                    'top20_fallback': _hp_report.get('top20_fallback', []),
                    'confidence_tag': _hp_report.get('confidence_tag'),
                    'num_predictors': _hp_report.get('num_predictors'),
                    'alpha_strict': _hp_report.get('alpha_strict'),
                    'alpha_bonferroni': _hp_report.get('alpha_bonferroni'),
                    'lookback': _hp_report.get('lookback'),
                }
        except Exception as _hp_e:
            json_output['high_prob_error'] = str(_hp_e)

        json_path = out_dir / "daily_report.json"
        with open(json_path, 'w') as f:
            json.dump(json_output, f, indent=2, ensure_ascii=False)

        # v6.10.0: 位置模板池 CSV 导出 (选10 + 选9, 便于 copy 到投注终端)
        import csv as _csv

        def _write_tpl_csv(path, groups, N):
            if not groups:
                return False
            with open(path, 'w', newline='', encoding='utf-8') as _pf:
                w = _csv.writer(_pf)
                w.writerow(['source_date', 'group_idx'] + [f'num_{i+1}' for i in range(N)])
                for i, g in enumerate(groups, 1):
                    w.writerow([g['source_date'], f'g{i}'] + g['numbers'])
            return True

        pt10_csv = out_dir / "position_templates_25_N10.csv"
        pt9_csv = out_dir / "position_templates_25_N9.csv"
        cc_csv = out_dir / "calibrated_combo_25_N10.csv"
        cc9_csv = out_dir / "calibrated_combo_25_N9.csv"
        _wrote_10 = _write_tpl_csv(pt10_csv, _tpl_export_10, 10)
        _wrote_9 = _write_tpl_csv(pt9_csv, _tpl_export_9, 9)

        def _write_cc_csv(path, groups, N):
            if not groups:
                return False
            with open(path, 'w', newline='', encoding='utf-8') as _pf:
                w = _csv.writer(_pf)
                w.writerow(['source_date', 'cm_count', 'group_idx'] + [f'num_{i+1}' for i in range(N)])
                for i, g in enumerate(groups, 1):
                    w.writerow([g['source_date'], g.get('cm_count', 0), f'g{i}'] + g['numbers'])
            return True

        _wrote_cc = _write_cc_csv(cc_csv, _cc_export, 10)
        _wrote_cc9 = _write_cc_csv(cc9_csv, _cc_export_n9, 9)

        print(f"\n  Saved: {report_path}")
        print(f"  Saved: {json_path}")
        if _wrote_10:
            print(f"  Saved: {pt10_csv}  (选10 first × {len(_tpl_export_10)} 组)")
        if _wrote_9:
            print(f"  Saved: {pt9_csv}  (选9 first × {len(_tpl_export_9)} 组)")
        if _wrote_cc:
            print(f"  Saved: {cc_csv}  (选10 calibrated_combo × {len(_cc_export)} 组)")
        if _wrote_cc9:
            print(f"  Saved: {cc9_csv}  (选9 calibrated_combo × {len(_cc_export_n9)} 组) ★★★")

        # v5.0.2: Grid Matrix 图像
        try:
            from Tools.we_grid_picker import render_matrix_image
            # 今日全中号码标注
            union_nums = set()
            for nums in today_groups.values():
                union_nums |= set(nums)
            grid_img_path = out_dir / "grid_matrix.png"
            render_matrix_image(
                target_date,
                picked_nums=union_nums,
                picked_10=set(today_groups.get('A', [])),
                avoid=sel['avoid'],
                save_path=str(grid_img_path)
            )
            print(f"  Saved: {grid_img_path}")

            # 前日验证图
            if verify_date and verify_data and verify_actual:
                prev_groups = verify_data.get('allhit_groups', verify_data.get('grid_picks', {}).get('allhit_groups', {}))
                if prev_groups:
                    prev_union = set()
                    for nums in (prev_groups.values() if isinstance(prev_groups, dict) else []):
                        prev_union |= set(nums) if isinstance(nums, list) else set()
                    if prev_union:
                        verify_img_dir = PRED_DIR / verify_date
                        verify_img_path = verify_img_dir / "grid_matrix.png"
                        render_matrix_image(
                            verify_date,
                            actual_nums=verify_actual,
                            picked_nums=prev_union,
                            picked_10=set(prev_groups.get('A', prev_groups.get('grid_10', []))),
                            avoid=verify_data.get('avoid', []),
                            save_path=str(verify_img_path)
                        )
                        print(f"  Saved: {verify_img_path} (verified)")
        except Exception as e:
            print(f"  Warning: grid matrix image failed: {e}")

    return sr, sel


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=f'KL8 准确率优先选号引擎 {ENGINE_VERSION}')
    parser.add_argument('--date', type=str, default=None)
    parser.add_argument('--backtest', action='store_true')
    parser.add_argument('--backtest-start', type=str, default=None)
    parser.add_argument('--backtest-periods', type=int, default=BACKTEST_WINDOW_PERIODS)
    parser.add_argument('--verbose', '-v', action='store_true')
    args = parser.parse_args()

    if args.backtest:
        df, target_cols = load_data()
        print(f"Running {ENGINE_VERSION} backtest...")
        results = backtest(
            df,
            target_cols,
            start_date=args.backtest_start,
            periods=args.backtest_periods,
            verbose=args.verbose,
        )
        print_backtest_results(results)
    else:
        target_date = args.date
        if target_date is None:
            df, _ = load_data()
            latest = df['date'].max()
            target_date = (latest + timedelta(days=1)).strftime('%Y-%m-%d')
        generate_report(target_date)
