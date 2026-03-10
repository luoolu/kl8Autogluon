#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KL8 每日一键运行脚本
用法:
    python Tools/run_daily.py           # 自动: 抓数据 → 训练模型 → 生成报告
    python Tools/run_daily.py --skip-fetch   # 跳过抓取(已有最新数据时)
    python Tools/run_daily.py --skip-train   # 跳过训练(已有当日predictions.csv)
    python Tools/run_daily.py --report-only  # 只生成报告(数据和预测都已就绪)
    python Tools/run_daily.py --date 2026-03-05  # 指定目标日期
"""

import os
import sys
import time
import argparse
import subprocess
from pathlib import Path
from datetime import datetime, timedelta

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = PROJECT_ROOT / "Tools"
FORECAST_DIR = PROJECT_ROOT / "kl8Forecasting"
DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
PRED_BASE = PROJECT_ROOT / "Forecasted" / "kl8"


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


def get_latest_data_date():
    """从 kl8_data.csv 获取最新开奖日期"""
    import csv
    last_date = None
    with open(DATA_FILE, encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            last_date = row[1].strip()
    return last_date


def get_forecast_date(data_date_str):
    """根据最新数据日期计算预测日期 (数据日+1天)"""
    dt = datetime.strptime(data_date_str, "%Y-%m-%d")
    return (dt + timedelta(days=1)).strftime("%Y-%m-%d")


def find_latest_pred_dir():
    """找到最新的有 predictions.csv 的目录"""
    candidates = sorted([
        d.name for d in PRED_BASE.iterdir()
        if d.is_dir() and d.name.startswith('2')
        and ((d / 'predictions.csv').exists() or (d / 'predictions_v2.csv').exists())
    ])
    return candidates[-1] if candidates else None


def step1_fetch():
    """步骤1: 抓取最新开奖数据"""
    return run_step(
        "抓取最新开奖数据 (fetch_lottery_data.py)",
        [sys.executable, str(TOOLS_DIR / "fetch_lottery_data.py")],
    )


def step2_train():
    """步骤2: 训练模型并生成预测"""
    return run_step(
        "训练模型 + 生成预测 (kl8_forecasting.py)",
        [sys.executable, str(FORECAST_DIR / "kl8_forecasting.py")],
    )


def step3_report(target_date=None):
    """步骤3: 运行准确率优先引擎生成报告"""
    cmd = [sys.executable, str(TOOLS_DIR / "accuracy_first_engine.py")]
    if target_date:
        cmd.extend(["--date", target_date])
    return run_step(
        f"准确率优先引擎报告 (accuracy_first_engine.py{' → ' + target_date if target_date else ''})",
        cmd,
    )


def step4_day_comparison(target_date):
    """步骤4: 日间分位对比分析 (可选, 失败不阻塞)"""
    comparison_script = TOOLS_DIR / "quantile_day_comparison.py"
    if not comparison_script.exists():
        log("quantile_day_comparison.py 不存在, 跳过", "SKIP")
        return True
    # 自动计算前一天
    from datetime import datetime, timedelta
    target_dt = datetime.strptime(target_date, "%Y-%m-%d")
    for days_back in range(1, 5):
        yesterday = (target_dt - timedelta(days=days_back)).strftime("%Y-%m-%d")
        if (PRED_BASE / yesterday / "predictions.csv").exists():
            cmd = [sys.executable, str(comparison_script),
                   "--today", target_date, "--yesterday", yesterday]
            return run_step(
                f"日间分位对比 ({yesterday} → {target_date})",
                cmd,
            )
    log("无前日预测数据, 跳过日间对比", "SKIP")
    return True


def main():
    parser = argparse.ArgumentParser(description="KL8 每日一键运行")
    parser.add_argument("--skip-fetch", action="store_true", help="跳过数据抓取")
    parser.add_argument("--skip-train", action="store_true", help="跳过模型训练")
    parser.add_argument("--report-only", action="store_true", help="只生成报告")
    parser.add_argument("--date", type=str, default=None, help="指定目标日期 (YYYY-MM-DD)")
    args = parser.parse_args()

    print("=" * 60)
    print("  KL8 每日一键预测流水线")
    print("=" * 60)
    log(f"项目根目录: {PROJECT_ROOT}")

    # ── 步骤 1: 抓取数据 ──
    if not args.report_only and not args.skip_fetch:
        if not step1_fetch():
            log("数据抓取失败，流程中止", "ERROR")
            sys.exit(1)
    else:
        log("跳过数据抓取", "SKIP")

    # 显示数据状态
    if DATA_FILE.exists():
        data_date = get_latest_data_date()
        log(f"数据最新日期: {data_date}")
    else:
        log("数据文件不存在，请先运行 fetch_lottery_data.py", "ERROR")
        sys.exit(1)

    # ── 步骤 2: 训练模型 ──
    if not args.report_only and not args.skip_train:
        forecast_date = args.date or get_forecast_date(data_date)
        pred_dir = PRED_BASE / forecast_date
        if (pred_dir / "predictions.csv").exists():
            log(f"预测文件已存在: {pred_dir / 'predictions.csv'}，跳过训练", "SKIP")
            log("如需重新训练，请删除该文件后重试")
        else:
            if not step2_train():
                log("模型训练失败，流程中止", "ERROR")
                sys.exit(1)
    else:
        log("跳过模型训练", "SKIP")

    # 确定报告目标日期
    target_date = args.date
    if not target_date:
        target_date = find_latest_pred_dir()
    if not target_date:
        log("未找到任何预测目录，无法生成报告", "ERROR")
        sys.exit(1)

    pred_dir = PRED_BASE / target_date
    if not (pred_dir / "predictions.csv").exists() and not (pred_dir / "predictions_v2.csv").exists():
        log(f"预测文件不存在: {pred_dir}，无法生成报告", "ERROR")
        sys.exit(1)

    log(f"报告目标日期: {target_date}")

    # ── 步骤 3: 生成报告 ──
    if not step3_report(target_date):
        log("报告生成失败", "ERROR")
        sys.exit(1)

    # ── 步骤 4: 日间分位对比 (可选) ──
    step4_day_comparison(target_date)

    # ── 汇总 ──
    report_file = pred_dir / "PRECISION_REPORT.md"
    json_file = pred_dir / "daily_report.json"

    print()
    print("=" * 60)
    print("  流水线完成!")
    print("=" * 60)
    log(f"数据最新日期:  {data_date}")
    log(f"预测目标日期:  {target_date}")
    log(f"预测文件:      {pred_dir / 'predictions.csv'}")
    if report_file.exists():
        log(f"分析报告:      {report_file}")
    if json_file.exists():
        log(f"回测结果:      {json_file}")
    print()
    print("下一步: 查看报告")
    print(f"  cat {report_file}")
    print()


if __name__ == "__main__":
    main()
