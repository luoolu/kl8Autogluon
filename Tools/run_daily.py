#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多彩种每日一键运行脚本
用法:
    python Tools/run_daily.py                          # 默认: kl8
    python Tools/run_daily.py --lottery kl8             # 快乐8
    python Tools/run_daily.py --lottery dlt             # 大乐透
    python Tools/run_daily.py --lottery ssq             # 双色球
    python Tools/run_daily.py --lottery all             # 全部
    python Tools/run_daily.py --lottery dlt --skip-fetch
    python Tools/run_daily.py --lottery ssq --skip-train
    python Tools/run_daily.py --lottery dlt --report-only
    python Tools/run_daily.py --lottery kl8 --date 2026-03-05
"""

import os
import sys
import csv
import time
import argparse
import subprocess
from pathlib import Path
from datetime import datetime, timedelta

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = PROJECT_ROOT / "Tools"

# ── 彩种配置 ──────────────────────────────────────────────

LOTTERY_CONFIGS = {
    'kl8': {
        'name': '快乐8',
        'data_file': PROJECT_ROOT / "Data" / "kl8_data.csv",
        'pred_base': PROJECT_ROOT / "Forecasted" / "kl8",
        'forecast_script': PROJECT_ROOT / "kl8Forecasting" / "kl8_forecasting.py",
        'engine_script': TOOLS_DIR / "accuracy_first_engine.py",
        'comparison_script': TOOLS_DIR / "quantile_day_comparison.py",
        'draw_days': None,  # 每日开奖
    },
    'dlt': {
        'name': '大乐透',
        'data_file': PROJECT_ROOT / "Data" / "dlt_data.csv",
        'pred_base': PROJECT_ROOT / "Forecasted" / "dlt",
        'forecast_script': PROJECT_ROOT / "dltForecasting" / "dlt_forecasting.py",
        'engine_script': TOOLS_DIR / "dlt_engine.py",
        'comparison_script': None,  # 暂无
        'draw_days': {0, 2, 5},  # 周一/三/六
    },
    'ssq': {
        'name': '双色球',
        'data_file': PROJECT_ROOT / "Data" / "ssq_data.csv",
        'pred_base': PROJECT_ROOT / "Forecasted" / "ssq",
        'forecast_script': PROJECT_ROOT / "ssqForecasting" / "ssq_forecasting.py",
        'engine_script': TOOLS_DIR / "ssq_engine.py",
        'comparison_script': None,  # 暂无
        'draw_days': {1, 3, 6},  # 周二/四/日
    },
}


def log(msg, level="INFO"):
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] [{level}] {msg}")


def run_step(description, cmd, cwd=None):
    """运行一个子步骤，实时输出日志"""
    log(f"开始: {description}")
    t0 = time.time()
    result = subprocess.run(
        cmd,
        cwd=cwd or str(PROJECT_ROOT),
        capture_output=False,
        text=True,
    )
    elapsed = time.time() - t0
    if result.returncode != 0:
        log(f"失败: {description} (耗时 {elapsed:.0f}s, 退出码 {result.returncode})", "ERROR")
        return False
    log(f"完成: {description} (耗时 {elapsed:.0f}s)")
    return True


def get_latest_data_date(data_file):
    """从数据文件获取最新开奖日期"""
    import subprocess
    result = subprocess.run(
        ['tail', '-1', str(data_file)],
        capture_output=True, text=True
    )
    if result.returncode == 0 and result.stdout.strip():
        return result.stdout.strip().split(',')[1]
    # fallback: iterate
    last_date = None
    with open(data_file, encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            last_date = row[1].strip()
    return last_date


def get_forecast_date(data_date_str, draw_days=None):
    """计算预测日期"""
    dt = datetime.strptime(data_date_str, "%Y-%m-%d")
    forecast = dt + timedelta(days=1)
    if draw_days:
        while forecast.weekday() not in draw_days:
            forecast += timedelta(days=1)
    return forecast.strftime("%Y-%m-%d")


_SOTA_HIDDENS = {256, 512, 1024}
_SOTA_WINDOWS = {50, 15, 10, 40}


def _parse_config(label: str) -> tuple[int, int] | None:
    """Parse 'h256_w50' → (256, 50); return None if not matching pattern."""
    parts = label.split("_")
    if len(parts) != 2 or not parts[0].startswith("h") or not parts[1].startswith("w"):
        return None
    try:
        return int(parts[0][1:]), int(parts[1][1:])
    except ValueError:
        return None


def write_sota_configs_csv(target_date: str, pred_base: "Path") -> bool:
    """Merge LSTM + xLSTM rows for SOTA hidden/window configs into one CSV."""
    date_dir = pred_base / target_date
    out_path = date_dir / "sota_configs_predictions.csv"
    num_cols = [f"num_{i}" for i in range(1, 21)]
    fieldnames = ["source", "config"] + num_cols

    rows: list[dict] = []
    for source, filename in (("lstm", "lstm_predictions.csv"), ("xlstm", "xlstm_predictions.csv")):
        csv_path = date_dir / filename
        if not csv_path.exists():
            continue
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                label = row.get("window", "")
                parsed = _parse_config(label)
                if parsed is None:
                    continue
                h, w = parsed
                if h in _SOTA_HIDDENS and w in _SOTA_WINDOWS:
                    out_row: dict = {"source": source, "config": label}
                    out_row.update({c: row.get(c, "") for c in num_cols})
                    rows.append(out_row)

    if not rows:
        return False
    # sort: lstm first, then xlstm; within each source by (hidden, window)
    rows.sort(key=lambda r: (r["source"], *(_parse_config(r["config"]) or (0, 0))))
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    log(f"SOTA configs CSV: {out_path} ({len(rows)} rows)")
    return True


def find_latest_pred_dir(pred_base):
    """找到最新的有 predictions.csv 的目录"""
    if not pred_base.exists():
        return None
    candidates = sorted([
        d.name for d in pred_base.iterdir()
        if d.is_dir() and d.name.startswith('2')
        and (d / 'predictions.csv').exists()
    ])
    return candidates[-1] if candidates else None


def run_pipeline(lottery_type, args):
    """运行单个彩种的完整流水线"""
    config = LOTTERY_CONFIGS[lottery_type]
    data_file = config['data_file']
    pred_base = config['pred_base']

    print()
    print("=" * 60)
    print(f"  {config['name']} ({lottery_type}) 每日预测流水线")
    print("=" * 60)

    # ── 步骤 1: 抓取数据 ──
    if not args.report_only and not args.skip_fetch:
        fetch_cmd = [sys.executable, str(TOOLS_DIR / "fetch_lottery_data.py"),
                     "--lottery", lottery_type]
        if not run_step(f"抓取{config['name']}数据", fetch_cmd):
            log(f"{config['name']}数据抓取失败", "ERROR")
            return False
    else:
        log("跳过数据抓取", "SKIP")

    if not data_file.exists():
        log(f"数据文件不存在: {data_file}", "ERROR")
        return False

    data_date = get_latest_data_date(data_file)
    log(f"数据最新日期: {data_date}")

    # ── 步骤 2: 训练模型 ──
    if not args.report_only and not args.skip_train:
        forecast_date = args.date or get_forecast_date(data_date, config['draw_days'])
        pred_dir = pred_base / forecast_date
        if (pred_dir / "predictions.csv").exists():
            log(f"预测文件已存在: {pred_dir / 'predictions.csv'}，跳过训练", "SKIP")
        else:
            if not run_step(
                f"训练{config['name']}模型",
                [sys.executable, str(config['forecast_script'])],
            ):
                log(f"{config['name']}模型训练失败", "ERROR")
                return False
    else:
        log("跳过模型训练", "SKIP")

    # 确定报告目标日期
    target_date = args.date
    if not target_date:
        target_date = find_latest_pred_dir(pred_base)
    if not target_date:
        log(f"未找到{config['name']}预测目录", "ERROR")
        return False

    pred_dir = pred_base / target_date
    if not (pred_dir / "predictions.csv").exists():
        log(f"预测文件不存在: {pred_dir}", "ERROR")
        return False

    log(f"报告目标日期: {target_date}")

    # ── 步骤 3: 生成报告 ──
    engine_cmd = [sys.executable, str(config['engine_script']), "--date", target_date]
    if not run_step(f"{config['name']}选号引擎报告", engine_cmd):
        log(f"{config['name']}报告生成失败", "ERROR")
        return False

    # ── 步骤 3.5: 信号健康摘要 ──
    json_file_check = pred_dir / "daily_report.json"
    if json_file_check.exists():
        try:
            import json as _json
            with open(json_file_check) as _f:
                _report = _json.load(_f)
            _health = _report.get('signal_health', {})
            if _health:
                _parts = []
                for _sig, _data in _health.items():
                    _st = _data.get('status', '?')
                    _short = _sig.split('_')[-1]
                    _parts.append(f"{_short}={_st}")
                log("信号健康: " + ", ".join(_parts[:6]))
            if _report.get('high_confidence_day'):
                log(f"🔥 高置信日 — 连续命中{_report.get('hit_streak', '?')}天")
        except Exception:
            pass

    # ── 步骤 4: 日间分位对比 (可选) ──
    if config['comparison_script'] and config['comparison_script'].exists():
        # 找前一天预测
        target_dt = datetime.strptime(target_date, "%Y-%m-%d")
        for days_back in range(1, 10):
            yesterday = (target_dt - timedelta(days=days_back)).strftime("%Y-%m-%d")
            if (pred_base / yesterday / "predictions.csv").exists():
                comparison_cmd = [sys.executable, str(config['comparison_script']),
                                  "--today", target_date, "--yesterday", yesterday]
                run_step(f"日间对比 ({yesterday} → {target_date})", comparison_cmd)
                break
        else:
            log("无前日预测数据, 跳过日间对比", "SKIP")

    # ── 步骤 5: WE Table Viewer + LSTM 预测 + WE分组选号 (KL8 only) ──
    if lottery_type == 'kl8':
        viewer_cmd = [sys.executable, str(TOOLS_DIR / "update_we_viewer.py")]
        run_step("更新 WE Table Viewer", viewer_cmd)
        lstm_cmd = [sys.executable, str(TOOLS_DIR / "lstm_predictor.py"), "--date", target_date]
        run_step("LSTM多窗口预测", lstm_cmd)
        # E55: xLSTM 多配置预测 (16 configs × 15s ≈ 4min on A6000)
        xlstm_cmd = [sys.executable, str(TOOLS_DIR / "xlstm_predictor.py"), "--date", target_date]
        run_step("xLSTM多配置预测", xlstm_cmd)
        # 合并 LSTM+xLSTM SOTA configs (h256/512/1024 × w10/15/40/50) 到单独 CSV
        write_sota_configs_csv(target_date, config['pred_base'])
        # v4.12.0 退役: WE 分组生成器 + E43 Cell-pattern + E45 jackpot.
        # 不再每日产 we_groups/we_cell_groups/we_jackpot CSV/JSON.
        # E54: 变长高概率号码选号器（跨 130 predictor 加权共识 + Monte Carlo null）
        hp_cmd = [sys.executable, str(TOOLS_DIR / "high_prob_picker.py"),
                  "--date", target_date, "--lookback", "28",
                  "--n-iter", "25000", "--write-outputs", "--update-tracker"]
        run_step("高概率号码(变长)", hp_cmd)
        yhit_cmd = [sys.executable, str(TOOLS_DIR / "yesterday_hit_report.py"),
                    "--date", target_date]
        run_step("昨日日报命中回顾", yhit_cmd)
        # E67/E68/E70: LSTM 密度优化器 (20/22/25号池 walk-forward 回测 + 今日候选)
        density_cmd = [sys.executable, str(TOOLS_DIR / "lstm_density_optimizer.py"),
                       "--date", target_date, "--write"]
        run_step("LSTM 密度优化器 (E70)", density_cmd)
        # LSTM+xLSTM ≥8/≥10 家族跟踪 + 今日高命中候选
        lfam_cmd = [sys.executable, str(TOOLS_DIR / "lstm_family_tracker.py"),
                    "--date", target_date]
        run_step("LSTM+xLSTM家族跟踪", lfam_cmd)
        # E58: LSTM 家族元选择器 (Top-10 / Pool-15 / Pool-20 / Top-25 号码排名)
        meta_cmd = [sys.executable, str(TOOLS_DIR / "lstm_meta_selector.py"),
                    "--date", target_date, "--write"]
        run_step("LSTM 元选择器", meta_cmd)
        # E58b: LSTM+xLSTM 深度挖掘 (家族 rollup + Top-15 交/并/频 + 跨家族共识 + Plan E2/F2/G2/H/J)
        deep_cmd = [sys.executable, str(TOOLS_DIR / "lstm_xlstm_deep_analysis.py"),
                    "--date", target_date, "--write"]
        run_step("LSTM+xLSTM 深度挖掘", deep_cmd)
        # E59: 高级号码池 (regime + 频率阈值 + 数字级贪心 + anchor 结构 + 全部回测)
        adv_cmd = [sys.executable, str(TOOLS_DIR / "lstm_xlstm_pool_advanced.py"),
                   "--date", target_date, "--write"]
        run_step("LSTM+xLSTM 高级池", adv_cmd)
        # E60: Hot/Cold/Overdue 增强 (replace 5 cold Pareto-dominate baseline)
        hco_cmd = [sys.executable, str(TOOLS_DIR / "hot_cold_overdue.py"),
                   "--date", target_date, "--write"]
        run_step("Hot/Cold/Overdue 增强", hco_cmd)
        # E61: hybrid replace recipes × multi-base (cold+overdue, weighted base)
        hyb_cmd = [sys.executable, str(TOOLS_DIR / "hybrid_replace_explorer.py"),
                   "--date", target_date, "--write"]
        run_step("Hybrid Replace 探索", hyb_cmd)
        # E64: top-3 SOTA strategy ensemble (union/intersection/majority)
        ens_cmd = [sys.executable, str(TOOLS_DIR / "strategy_ensemble.py"),
                   "--date", target_date, "--write"]
        run_step("Strategy Ensemble", ens_cmd)
        # E62: 跨工具 SOTA 自动推荐 (单一权威来源 — DAILY_SOTA.md)
        sota_cmd = [sys.executable, str(TOOLS_DIR / "daily_sota_recommender.py"),
                    "--date", target_date, "--write"]
        run_step("Daily SOTA 推荐", sota_cmd)

    # ── 汇总 ──
    report_file = pred_dir / "PRECISION_REPORT.md"
    json_file = pred_dir / "daily_report.json"

    log(f"数据最新日期:  {data_date}")
    log(f"预测目标日期:  {target_date}")
    if report_file.exists():
        log(f"分析报告:      {report_file}")
    if json_file.exists():
        log(f"回测结果:      {json_file}")
    yhit_file = pred_dir / "YESTERDAY_HITS.md"
    if yhit_file.exists():
        log(f"昨日命中回顾:  {yhit_file}")
    sota_csv = pred_dir / "sota_configs_predictions.csv"
    if sota_csv.exists():
        log(f"SOTA configs CSV: {sota_csv}")
    for name, label in (
        ("HIGH_HIT_CANDIDATES.md", "高命中候选:    "),
        ("LSTM_META_SELECTOR.md",  "LSTM 元选择:   "),
        ("LSTM_XLSTM_DEEP_ANALYSIS.md", "LSTM+xLSTM 深挖:"),
        ("ADVANCED_POOL_ANALYSIS.md", "高级号码池:    "),
        ("HOT_COLD_OVERDUE_ANALYSIS.md", "冷热遗漏增强:  "),
        ("HYBRID_REPLACE_ANALYSIS.md", "Hybrid Replace:"),
        ("ENSEMBLE_ANALYSIS.md", "Strategy Ensemble:"),
        ("DAILY_SOTA.md", "★ 今日 SOTA:   "),
    ):
        p = pred_dir / name
        if p.exists():
            log(f"{label}{p}")

    return True


def main():
    parser = argparse.ArgumentParser(description="多彩种每日一键运行")
    parser.add_argument("--lottery", type=str, default="kl8",
                        choices=['kl8', 'dlt', 'ssq', 'all'],
                        help="彩种 (默认: kl8)")
    parser.add_argument("--skip-fetch", action="store_true", help="跳过数据抓取")
    parser.add_argument("--skip-train", action="store_true", help="跳过模型训练")
    parser.add_argument("--report-only", action="store_true", help="只生成报告")
    parser.add_argument("--date", type=str, default=None, help="指定目标日期 (YYYY-MM-DD)")
    args = parser.parse_args()

    if args.lottery == 'all':
        targets = ['kl8', 'dlt', 'ssq']
    else:
        targets = [args.lottery]

    results = {}
    for lt in targets:
        results[lt] = run_pipeline(lt, args)

    print()
    print("=" * 60)
    print("  流水线汇总")
    print("=" * 60)
    for lt, ok in results.items():
        name = LOTTERY_CONFIGS[lt]['name']
        status = "成功" if ok else "失败"
        print(f"  {name}: {status}")
    print()

    if not all(results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
