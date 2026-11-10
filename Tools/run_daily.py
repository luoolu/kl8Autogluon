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

import sys
import csv
import time
import argparse
import shutil
import subprocess
from pathlib import Path
from datetime import datetime, timedelta

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = PROJECT_ROOT / "Tools"

# ── 彩种配置 ──────────────────────────────────────────────

LOTTERY_CONFIGS = {
    "kl8": {
        "name": "快乐8",
        "data_file": PROJECT_ROOT / "Data" / "kl8_data.csv",
        "pred_base": PROJECT_ROOT / "Forecasted" / "kl8",
        "forecast_script": PROJECT_ROOT / "kl8Forecasting" / "kl8_forecasting.py",
        "engine_script": TOOLS_DIR / "accuracy_first_engine.py",
        "comparison_script": TOOLS_DIR / "quantile_day_comparison.py",
        "draw_days": None,  # 每日开奖
    },
    "dlt": {
        "name": "大乐透",
        "data_file": PROJECT_ROOT / "Data" / "dlt_data.csv",
        "pred_base": PROJECT_ROOT / "Forecasted" / "dlt",
        "forecast_script": PROJECT_ROOT / "dltForecasting" / "dlt_forecasting.py",
        "engine_script": TOOLS_DIR / "dlt_engine.py",
        "comparison_script": None,  # 暂无
        "draw_days": {0, 2, 5},  # 周一/三/六
    },
    "ssq": {
        "name": "双色球",
        "data_file": PROJECT_ROOT / "Data" / "ssq_data.csv",
        "pred_base": PROJECT_ROOT / "Forecasted" / "ssq",
        "forecast_script": PROJECT_ROOT / "ssqForecasting" / "ssq_forecasting.py",
        "engine_script": TOOLS_DIR / "ssq_engine.py",
        "comparison_script": None,  # 暂无
        "draw_days": {1, 3, 6},  # 周二/四/日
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
        log(
            f"失败: {description} (耗时 {elapsed:.0f}s, 退出码 {result.returncode})",
            "ERROR",
        )
        return False
    log(f"完成: {description} (耗时 {elapsed:.0f}s)")
    return True


def _run_with_retry(description, cmd, attempts=3, delay=60, run_fn=None, sleep_fn=None):
    """运行一个步骤, 失败时按 delay 秒重试 (用于抓取等可能遇到瞬时网络抖动的步骤).

    成功立即返回 True; 全部 attempts 次都失败返回 False.
    run_fn / sleep_fn 可注入以便测试。
    """
    run_fn = run_fn or run_step
    sleep_fn = sleep_fn or time.sleep
    for attempt in range(1, attempts + 1):
        if run_fn(description, cmd):
            return True
        if attempt < attempts:
            log(
                f"{description} 第 {attempt}/{attempts} 次失败, {delay}s 后重试", "WARN"
            )
            sleep_fn(delay)
    return False


def _data_advanced(before, after):
    """抓取后数据是否真的前进了一期 (最新开奖日期变新).

    before/after 为 'YYYY-MM-DD' 字符串或 None。ISO 日期可直接按字典序比较。
    """
    if not after:
        return False
    if not before:
        return True
    return after > before


def _data_fresh_for_target(data_date, draw_days=None, target_date=None, today=None):
    """最新数据是否足够支撑目标预测日期.

    KL8 每天开奖: 2026-06-30 的开奖数据支撑 2026-07-01 的预测。
    若 2026-07-01 早上仍只有 2026-06-29 数据, 只能支撑 2026-06-30,
    应继续等待上游更新, 而不是重跑昨天报表。
    """
    if not data_date:
        return False
    expected = target_date or today or datetime.now().strftime("%Y-%m-%d")
    return get_forecast_date(data_date, draw_days) >= expected


def get_latest_data_date(data_file):
    """从数据文件获取最新开奖日期"""
    import subprocess

    result = subprocess.run(
        ["tail", "-1", str(data_file)], capture_output=True, text=True
    )
    if result.returncode == 0 and result.stdout.strip():
        return result.stdout.strip().split(",")[1]
    # fallback: iterate
    last_date = None
    with open(data_file, encoding="utf-8") as f:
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
    for source, filename in (
        ("lstm", "lstm_predictions.csv"),
        ("xlstm", "xlstm_predictions.csv"),
    ):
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
    candidates = sorted(
        [
            d.name
            for d in pred_base.iterdir()
            if d.is_dir()
            and d.name.startswith("2")
            and (d / "predictions.csv").exists()
        ]
    )
    return candidates[-1] if candidates else None


def run_pipeline(lottery_type, args):
    """运行单个彩种的完整流水线"""
    config = LOTTERY_CONFIGS[lottery_type]
    data_file = config["data_file"]
    pred_base = config["pred_base"]

    print()
    print("=" * 60)
    print(f"  {config['name']} ({lottery_type}) 每日预测流水线")
    print("=" * 60)

    # ── 步骤 1: 抓取数据 ──
    if not args.report_only and not args.skip_fetch:
        fetch_cmd = [
            sys.executable,
            str(TOOLS_DIR / "fetch_lottery_data.py"),
            "--lottery",
            lottery_type,
        ]

        def fetch_step_with_freshness(description, cmd):
            if not run_step(description, cmd):
                return False
            date_after = get_latest_data_date(data_file) if data_file.exists() else None
            if _data_fresh_for_target(
                date_after,
                config["draw_days"],
                target_date=args.date,
            ):
                return True
            forecast_after = (
                get_forecast_date(date_after, config["draw_days"])
                if date_after
                else "未知"
            )
            expected = args.date or datetime.now().strftime("%Y-%m-%d")
            log(
                f"数据仍未支撑目标日期: 最新开奖 {date_after}, "
                f"可预测 {forecast_after}, 目标 {expected}",
                "WARN",
            )
            return False

        if not _run_with_retry(
            f"抓取{config['name']}数据",
            fetch_cmd,
            attempts=args.fetch_attempts,
            delay=args.fetch_delay,
            run_fn=fetch_step_with_freshness,
        ):
            log(f"{config['name']}数据抓取失败或未更新到目标日期 (已重试)", "ERROR")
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
        forecast_date = args.date or get_forecast_date(data_date, config["draw_days"])
        pred_dir = pred_base / forecast_date
        if (pred_dir / "predictions.csv").exists() and not args.force_train:
            log(
                f"预测文件已存在: {pred_dir / 'predictions.csv'}，跳过训练 "
                f"(改了模型/指标/时间轴请加 --force-train)",
                "SKIP",
            )
        else:
            if (pred_dir / "predictions.csv").exists():
                log("--force-train: 清除旧 AG 产物后重训", "INFO")
                for stale in (
                    "predictions.csv",
                    "predictions_detailed.csv",
                    "feature_importance.csv",
                    "forecast_diagnostics.json",
                ):
                    (pred_dir / stale).unlink(missing_ok=True)
                shutil.rmtree(pred_dir / "ag_models", ignore_errors=True)
            if not run_step(
                f"训练{config['name']}模型",
                [sys.executable, str(config["forecast_script"])],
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
    engine_cmd = [sys.executable, str(config["engine_script"]), "--date", target_date]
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
            _health = _report.get("signal_health", {})
            if _health:
                _parts = []
                for _sig, _data in _health.items():
                    _st = _data.get("status", "?")
                    _short = _sig.split("_")[-1]
                    _parts.append(f"{_short}={_st}")
                log("信号健康: " + ", ".join(_parts[:6]))
            if _report.get("high_confidence_day"):
                # 连续命中是事后描述: 开奖独立, 连中几天都不改变今天的概率 (E111)
                log(
                    f"Top-5 已连续 {_report.get('hit_streak', '?')} 天高于 25% 基线 "
                    "(描述性, 不预示今日)"
                )
        except Exception:
            pass

    # ── 步骤 4: WE Table Viewer + LSTM 预测 (KL8 only) ──
    if lottery_type == "kl8":
        viewer_cmd = [sys.executable, str(TOOLS_DIR / "update_we_viewer.py")]
        run_step("更新 WE Table Viewer", viewer_cmd)
        lstm_cmd = [
            sys.executable,
            str(TOOLS_DIR / "lstm_predictor.py"),
            "--date",
            target_date,
        ]
        run_step("LSTM多窗口预测", lstm_cmd)
        # Phase 2 — LSTM with cycle / dow / tail-imbalance covariates.
        # Runs in parallel to the baseline so E97 can use both as signal sources.
        lstm_cov_cmd = [
            sys.executable,
            str(TOOLS_DIR / "lstm_predictor.py"),
            "--date",
            target_date,
            "--with-covariates",
            "--label-suffix",
            "cov",
        ]
        run_step("LSTM with covariates (Phase 2)", lstm_cov_cmd)
        xlstm_cmd = [
            sys.executable,
            str(TOOLS_DIR / "xlstm_predictor.py"),
            "--date",
            target_date,
        ]
        run_step("xLSTM多配置预测", xlstm_cmd)
        # Phase 2 — xLSTM with covariates.
        xlstm_cov_cmd = [
            sys.executable,
            str(TOOLS_DIR / "xlstm_predictor.py"),
            "--date",
            target_date,
            "--with-covariates",
            "--label-suffix",
            "cov",
        ]
        run_step("xLSTM with covariates (Phase 2)", xlstm_cov_cmd)
        # E90: 稀疏统计预测 (Croston/ADIDA/IMAPA/NPTS — 6 个 AG 模型在 80 个 0/1 序列上)
        sparse_cmd = [
            sys.executable,
            str(TOOLS_DIR / "sparse_stat_predictor.py"),
            "--date",
            target_date,
            "--cutoff",
            target_date,
        ]
        run_step("E90 稀疏统计预测", sparse_cmd)
        # E91: NeuralForecast 深度模型 (DeepAR Bernoulli + NHITS + PatchTST 在 80 个 0/1 序列上)
        nf_cmd = [
            sys.executable,
            str(TOOLS_DIR / "neural_forecast_predictor.py"),
            "--date",
            target_date,
            "--cutoff",
            target_date,
            "--max-steps",
            "100",
        ]
        run_step("E91 NeuralForecast 预测 (preview)", nf_cmd)
        # E142: TimesFM 3.0 基础模型 (零样本 + LoRA 微调 × 单变量 + 原生多变量)
        # → foundation_predictions.csv, 下游 generate_all_methods_summary 已接。
        # 追踪信号流, 未进 SOTA 号池 (需 E142 预注册判定 CI 下界 > 0.25)。
        if not getattr(args, "skip_timesfm3", False):
            tfm3_cmd = [
                sys.executable,
                str(TOOLS_DIR / "timesfm3_predictor.py"),
                "--date",
                target_date,
                "--cutoff",
                target_date,
            ]
            run_step("E142 TimesFM 3.0 预测 (零样本 + LoRA 微调)", tfm3_cmd)
        else:
            log("跳过 TimesFM 3.0 预测", "SKIP")
        # E154: Timestral-209M (Mistral) 零样本, 单变量 + 多变量 → timestral_predictions.csv。
        # 回放 NEGATIVE (top-10 2.507, BH q .88), 只作追踪流。
        if not getattr(args, "skip_timestral", False):
            timestral_cmd = [
                sys.executable,
                str(TOOLS_DIR / "timestral_predictor.py"),
                "--date",
                target_date,
                "--cutoff",
                target_date,
            ]
            run_step("E154 Timestral-209M 预测 (追踪流)", timestral_cmd)
        else:
            log("跳过 Timestral 预测", "SKIP")
        # 合并 LSTM+xLSTM SOTA configs (h256/512/1024 × w10/15/40/50) 到单独 CSV
        write_sota_configs_csv(target_date, config["pred_base"])
        # E67-E75: LSTM 密度优化器 (walk-forward 回测 + 今日号码池)
        density_cmd = [
            sys.executable,
            str(TOOLS_DIR / "lstm_density_optimizer.py"),
            "--date",
            target_date,
            "--write",
        ]
        run_step("LSTM 密度优化器 (E67-E75)", density_cmd)
        # E54: 变长高概率号码（AG + LSTM + xLSTM 加权共识）。
        # 必须早于 E97 P5：其 AG-Bonferroni 注读取 high_prob_report.json，缺失时静默回退。
        hp_cmd = [
            sys.executable,
            str(TOOLS_DIR / "high_prob_picker.py"),
            "--date",
            target_date,
            "--lookback",
            "28",
            "--n-iter",
            "25000",
            "--write-outputs",
            "--update-tracker",
        ]
        run_step("高概率号码(变长)", hp_cmd)
        # E97 Hyper-Consensus (top-K 交集锚池 + 统计补足)
        e97_hyp_cmd = [
            sys.executable,
            str(TOOLS_DIR / "e97_hyper_consensus.py"),
            "--date",
            target_date,
        ]
        run_step("E97 Hyper-Consensus 锚池", e97_hyp_cmd)
        # E97 Multi-Ticket (3 注 max-of-3 差异化策略)
        e97_mt_cmd = [
            sys.executable,
            str(TOOLS_DIR / "e97_multi_ticket.py"),
            "--date",
            target_date,
        ]
        run_step("E97 Multi-Ticket 三注差异化", e97_mt_cmd)
        # Phase 3 Track B — E97 P5 Multi-Ticket (5 注 max-of-K 差异化, 含 LSTM-cov + AG-Bonferroni)
        e97_p5_cmd = [
            sys.executable,
            str(TOOLS_DIR / "e97_p5_multi_ticket.py"),
            "--date",
            target_date,
        ]
        run_step("E97 P5 Multi-Ticket 五注差异化 (Phase 3)", e97_p5_cmd)
        # E97 Hyper-Consensus 滚动 60 天 tracker (回写昨日命中)
        e97_tracker_cmd = [
            sys.executable,
            str(TOOLS_DIR / "hyper_consensus_tracker.py"),
            "--date",
            target_date,
        ]
        run_step("E97 Hyper-Consensus tracker (滚动 60 天)", e97_tracker_cmd)
        # 昨日命中回顾 — 必须在 E97 + tracker 之后, 因为多 tier 报告读取这些产物
        yhit_cmd = [
            sys.executable,
            str(TOOLS_DIR / "yesterday_hit_report.py"),
            "--date",
            target_date,
        ]
        run_step(
            "昨日命中回顾 (多 tier: 单池/Multi-Ticket/Hyper-Consensus/历史日历)",
            yhit_cmd,
        )
        # LSTM+xLSTM ≥8/≥10 家族跟踪 + 今日高命中候选
        lfam_cmd = [
            sys.executable,
            str(TOOLS_DIR / "lstm_family_tracker.py"),
            "--date",
            target_date,
        ]
        run_step("LSTM+xLSTM 家族跟踪", lfam_cmd)
        # SOTA 推荐摘要 (读取密度优化器结果 → DAILY_SOTA.md)
        sota_cmd = [
            sys.executable,
            str(TOOLS_DIR / "daily_sota_recommender.py"),
            "--date",
            target_date,
            "--write",
        ]
        run_step("Daily SOTA 推荐", sota_cmd)
        # 头版 Elite 策略推荐 (基于历史 ≥50% 命中策略加权投票 → ELITE_HEADLINE.md + prepend PRECISION_REPORT.md)
        # 必须在 engine 和 yesterday_hit_report 之后执行, 以确保扫描到最新的 YESTERDAY_HITS.md
        elite_cmd = [
            sys.executable,
            str(TOOLS_DIR / "elite_strategy_headline.py"),
            "--date",
            target_date,
        ]
        run_step("头版 Elite 策略推荐", elite_cmd)
        # E57: 多池 vote 每日推荐 (稳态/增益/大注 三套号码)
        e57_cmd = [
            sys.executable,
            str(TOOLS_DIR / "e57_multipool_daily.py"),
            "--date",
            target_date,
            "--write",
        ]
        run_step("E57 多池 vote 推荐", e57_cmd)

    # ── 汇总 ──
    report_file = pred_dir / "PRECISION_REPORT.md"
    json_file = pred_dir / "daily_report.json"

    log(f"数据最新日期:  {data_date}")
    log(f"预测目标日期:  {target_date}")
    if report_file.exists():
        log(f"分析报告:      {report_file}")
    if json_file.exists():
        log(f"回测结果:      {json_file}")
    sota_csv = pred_dir / "sota_configs_predictions.csv"
    if sota_csv.exists():
        log(f"SOTA configs CSV: {sota_csv}")
    for name, label in (
        ("LSTM_DENSITY_OPTIMIZER.md", "密度优化器:    "),
        ("HIGH_HIT_CANDIDATES.md", "高命中候选:    "),
        ("YESTERDAY_HITS.md", "昨日命中回顾:  "),
        ("DAILY_SOTA.md", "★ 今日 SOTA:   "),
        ("ELITE_HEADLINE.md", "🏆 头版推荐:   "),
    ):
        p = pred_dir / name
        if p.exists():
            log(f"{label}{p}")

    # 全方法预测汇总
    try:
        import subprocess as _sp

        _sp.run(
            [
                sys.executable,
                str(TOOLS_DIR / "generate_all_methods_summary.py"),
                "--date",
                target_date,
            ],
            check=True,
            cwd=str(PROJECT_ROOT),
        )
        log(f"全方法汇总:    {pred_dir / 'ALL_METHODS_PREDICTIONS.md'}")
    except Exception as e:
        log(f"⚠️ 全方法汇总生成失败: {e}")

    # 流水线健康 (kl8 only: 它核对的全方法汇总只有 kl8 有): 各类方法当日条目数 vs
    # 此前 14 份快照中位数, 骤降或归零即报错。2026-09 曾静默丢失 AG 深度模型/NF/TimesFM3 LoRA 一周。
    if lottery_type == "kl8":
        try:
            _sp.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "pipeline_health.py"),
                    "--date",
                    target_date,
                    "--forecast-dir",
                    str(pred_base),
                ],
                check=True,
                cwd=str(PROJECT_ROOT),
            )
            log(f"流水线健康:    {pred_dir / 'PIPELINE_HEALTH.md'}")
        except Exception as e:
            log(
                f"流水线健康检查未通过或出错: {e} — 见 {pred_dir / 'PIPELINE_HEALTH.md'}",
                "ERROR",
            )

    # 方法命中率统计
    try:
        _sp.run(
            [
                sys.executable,
                str(TOOLS_DIR / "method_hit_tracker.py"),
                "--date",
                target_date,
            ],
            check=True,
            cwd=str(PROJECT_ROOT),
        )
        log(f"方法统计:      {pred_dir / 'METHOD_STATS.md'}")
    except Exception as e:
        log(f"⚠️ 方法统计生成失败: {e}")

    # 40%+/45%+ 独立跟踪: 汇总完成后冻结当期候选, 按 issue 结算既有记录。
    if lottery_type == "kl8":
        try:
            _sp.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "high_hit_daily_tracker.py"),
                    "--date",
                    target_date,
                    "--data",
                    str(data_file),
                    "--forecast-dir",
                    str(pred_base),
                ],
                check=True,
                cwd=str(PROJECT_ROOT),
            )
            log(f"40%+/45%+追踪: {pred_dir / 'HIGH_HIT_40_45.md'}")
        except Exception as e:
            log(f"40%+/45%+追踪生成失败, 继续其他报告: {e}", "WARN")

    # E150 固定票 (kl8 only): 四张冻结票每期不变, 逐期结算; 放在 40%+/45%+ 追踪之后,
    # 以便读到当日刚结算的 E148 每日三票做同期对比。
    if lottery_type == "kl8":
        try:
            _sp.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "fixed_ticket_tracker.py"),
                    "--date",
                    target_date,
                    "--data",
                    str(data_file),
                    "--forecast-dir",
                    str(pred_base),
                ],
                check=True,
                cwd=str(PROJECT_ROOT),
            )
            log(f"固定票跟踪:    {pred_dir / 'FIXED_TICKETS.md'}")
        except Exception as e:
            log(f"固定票跟踪失败 (见当日 FIXED_TICKETS.md), 继续其他报告: {e}", "ERROR")

    # E155 选十分层网 (kl8 only): 冻结的 64 注 (8 层 × 8 注) 逐期结算, 并给出打 1..8 层的
    # 精确头奖概率与同预算缩短周期的打法。不是预测, 只读开奖数据与冻结文件。
    if lottery_type == "kl8":
        try:
            _sp.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "jackpot_net.py"),
                    "--date",
                    target_date,
                    "--data",
                    str(data_file),
                    "--forecast-dir",
                    str(pred_base),
                ],
                check=True,
                cwd=str(PROJECT_ROOT),
            )
            log(f"选十分层网:    {pred_dir / 'JACKPOT_NET.md'}")
        except Exception as e:
            log(f"选十分层网页面生成失败, 继续其他报告: {e}", "ERROR")

    # 命中趋势推荐 (E110, kl8 only): 捕获所有方法的多窗口命中趋势, surface 近期最热,
    # 并按目标分轨给出诚实组合方案 (冲命中数 vs 博命中率, 附 size-matched 概率)。
    if lottery_type == "kl8":
        try:
            _sp.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "method_trend_picker.py"),
                    "--date",
                    target_date,
                ],
                check=True,
                cwd=str(PROJECT_ROOT),
            )
            log(f"命中趋势推荐:  {pred_dir / 'TREND_RECOMMENDATION.md'}")
        except Exception as e:
            log(f"⚠️ 命中趋势推荐生成失败: {e}")

    # 多次 50%+ 命中方法追踪 (E114, kl8 only): 单独文件, 跨所有方法跟踪历史 ≥2 次清 50%+
    # 的方法, 给近 1周/2周/3周/1月 命中次数 + 下期 50%+ 概率 (i.i.d. 常数), 按频率降序。
    if lottery_type == "kl8":
        try:
            _sp.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "multi_50_tracker.py"),
                    "--date",
                    target_date,
                ],
                check=True,
                cwd=str(PROJECT_ROOT),
            )
            log(f"多次50+追踪:   {pred_dir / 'MULTI_50_TRACKER.md'}")
        except Exception as e:
            log(f"⚠️ 多次50+追踪生成失败: {e}")

    # 当日最高命中方法 × 交集号码 (E119, kl8 only): 昨日 Top-K 高命中方法 + 多次50+
    # 短周期雷达方法的今日池, 同池合并后逐号投票, 输出高密度交集号推荐。
    if lottery_type == "kl8":
        try:
            _sp.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "daily_top_intersection.py"),
                    "--date",
                    target_date,
                ],
                check=True,
                cwd=str(PROJECT_ROOT),
            )
            log(f"高命中交集号:  {pred_dir / 'TODAY_TOP_INTERSECTION.md'}")
        except Exception as e:
            log(f"⚠️ 高命中交集号生成失败: {e}")

    # 规律×周期×趋势 综合推荐 (E129, kl8 only): 不追单日冠军, 综合各方法的历史
    # 45+/50+ 规律、周期到位度与近期趋势合成 0-1 分, Top 池加权投票出综合推荐池,
    # 目标为短周期高命中 (短观察窗内等到一次 ≥45%/50%), 附无泄漏回放对照 i.i.d. 基率。
    if lottery_type == "kl8":
        try:
            _sp.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "composite_recommender.py"),
                    "--date",
                    target_date,
                ],
                check=True,
                cwd=str(PROJECT_ROOT),
            )
            log(f"综合推荐:      {pred_dir / 'COMPOSITE_RECOMMENDATION.md'}")
        except Exception as e:
            log(f"⚠️ 综合推荐生成失败: {e}")

    # 高密度去相关多池 (E115, kl8 only): N 个两两不相交的小池, 用组合学方差杠杆
    # 提升"当日至少一池 ≥50%/60%"的观测频率 (i.i.d. 下唯一诚实的 50+ 频率杠杆)。
    if lottery_type == "kl8":
        try:
            _sp.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "high_density_pools.py"),
                    "--date",
                    target_date,
                ],
                check=True,
                cwd=str(PROJECT_ROOT),
            )
            log(f"高密度多池:    {pred_dir / 'HIGH_DENSITY_POOLS.md'}")
        except Exception as e:
            log(f"⚠️ 高密度多池生成失败: {e}")

    # 方法库多样性审计 (E137, kl8 only): 名义 488 个方法池实际只值 ~4.3 个
    # 有效独立池 (平均两两 Jaccard 0.23)。报告 K_eff / 分组冗余度 / 冗余对,
    # 并给出"互补优选 N 注"。纯度量不预测 —— 期望恒 0.25×size, 改变的只是
    # 当日至少一池高命中的观测频率。
    if lottery_type == "kl8":
        try:
            _sp.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "method_diversity_audit.py"),
                    "--date",
                    target_date,
                ],
                check=True,
                cwd=str(PROJECT_ROOT),
            )
            log(f"多样性审计:    {pred_dir / 'METHOD_DIVERSITY.md'}")
        except Exception as e:
            log(f"⚠️ 多样性审计生成失败: {e}")

    # 最高置信号核 (E116, kl8 only): 全方法投票最多且不与昨日重复的 top-k 号 (描述性),
    # 附每号票数/冷热/遗漏 + 诚实声明 (逐号恒 25%; 175 天无泄漏无一规律 CI 下界 > 25%)。
    if lottery_type == "kl8":
        try:
            _sp.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "confidence_core.py"),
                    "--date",
                    target_date,
                ],
                check=True,
                cwd=str(PROJECT_ROOT),
            )
            log(f"最高置信号核:  {pred_dir / 'CONFIDENCE_CORE.md'}")
        except Exception as e:
            log(f"⚠️ 最高置信号核生成失败: {e}")

    # 每日最高置信选1..10 (E133, kl8 only): E128 率加权池投票 × 冷热/遗漏温和融合
    # → 嵌套选1..10 推荐 + 无泄漏回放全中频率/最近命中。逐号恒 25%, 排序/缩票参考。
    if lottery_type == "kl8":
        try:
            _sp.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "confidence_picks.py"),
                    "--date",
                    target_date,
                ],
                check=True,
                cwd=str(PROJECT_ROOT),
            )
            log(f"最高置信选k:   {pred_dir / 'CONFIDENCE_PICKS.md'}")
        except Exception as e:
            log(f"⚠️ 最高置信选k生成失败: {e}")

    # lstm_cov 每日变化可视化分析 (E134, kl8 only): 配置换血度 Jaccard、共识交点/
    # 多日交集/新进/掉出、共识∩冷7 遗漏点、20 条位置曲线接线 + 热力图 PNG,
    # 各信号无泄漏回放命中率 vs 25% 基线。观察面板, 非概率优势。
    if lottery_type == "kl8":
        try:
            _sp.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "lstm_cov_visual_analyzer.py"),
                    "--date",
                    target_date,
                ],
                check=True,
                cwd=str(PROJECT_ROOT),
            )
            log(f"cov可视化分析: {pred_dir / 'LSTM_COV_VISUAL.md'}")
        except Exception as e:
            log(f"⚠️ cov可视化分析生成失败: {e}")

    # 选k全中方案规划 (E118, kl8 only): 选5..10 每档给当日单式推荐 (投票 top-k,
    # drop_yesterday) + 全包池成本-概率表 (超几何) + 无泄漏历史命中分布。
    if lottery_type == "kl8":
        try:
            _sp.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "pick_k_planner.py"),
                    "--date",
                    target_date,
                ],
                check=True,
                cwd=str(PROJECT_ROOT),
            )
            log(f"选k全中方案:   {pred_dir / 'PICK_K_PLANNER.md'}")
        except Exception as e:
            log(f"⚠️ 选k全中方案生成失败: {e}")

    # 多日前瞻高密度/交集号预测 (E131, kl8 only): 全方法 45+/50+ 趋势总表 + 下期高
    # 命中方法预判, 融合冷热/遗漏, 输出『今日 + 未来 N 期』滚动交集号/高密度号。
    # 逐号恒 25%; N>1 为覆盖性外推 (无真实开奖), 非概率增益。
    if lottery_type == "kl8":
        try:
            _sp.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "multiday_forecast.py"),
                    "--date",
                    target_date,
                ],
                check=True,
                cwd=str(PROJECT_ROOT),
            )
            log(f"多日前瞻预测:  {pred_dir / 'MULTIDAY_FORECAST.md'}")
        except Exception as e:
            log(f"⚠️ 多日前瞻预测生成失败: {e}")

    # 长周期全中组规划 (E132, kl8 only): 选10/9/8、≤5 组的『时间-预算-概率』表
    # (一周/一月/半年 time-to-hit) + 全包覆盖设计。单注全中概率固定无法保证;
    # 组合学只能用时间/钱换累计概率, EV≈57.5% 长期为负。
    if lottery_type == "kl8":
        try:
            _sp.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "guaranteed_pick_planner.py"),
                    "--date",
                    target_date,
                ],
                check=True,
                cwd=str(PROJECT_ROOT),
            )
            log(f"全中组规划:    {pred_dir / 'GUARANTEED_PICK_PLAN.md'}")
        except Exception as e:
            log(f"⚠️ 全中组规划生成失败: {e}")

    # 最优选号器结论 (kl8 only): 读 method_stats.json (top∪reliable) 按 CI 下界
    # 加冕各目标的最优 picker，写 OPTIMAL_PICKER.md + 在报告顶部加紧凑横幅。
    # 先于 E101 诚实头版运行，使 E101 头版保持最顶、本横幅紧随其下 (标记不同,互不覆盖)。
    if lottery_type == "kl8":
        try:
            _sp.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "optimal_picker.py"),
                    "--date",
                    target_date,
                ],
                check=True,
                cwd=str(PROJECT_ROOT),
            )
            log(f"最优选号器:    {pred_dir / 'OPTIMAL_PICKER.md'}")
        except Exception as e:
            log(f"⚠️ 最优选号器生成失败: {e}")

    # E101 诚实头版 (kl8 only) — 最后一步: 用 CI 实证重排推荐, 置于报告最顶
    if lottery_type == "kl8":
        try:
            _sp.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "e101_honest_headline.py"),
                    "--date",
                    target_date,
                ],
                check=True,
                cwd=str(PROJECT_ROOT),
            )
            log(f"E101 诚实头版:  {pred_dir / 'E101_HONEST_HEADLINE.md'}")
        except Exception as e:
            log(f"⚠️ E101 诚实头版生成失败: {e}")

    return True


def _publish_pathspecs(lottery: str, date: str) -> list[str]:
    """Repo-relative pathspecs to stage for the daily auto-publish (pure).

    Deliberately scoped so unrelated code edits are NEVER swept into the daily
    commit: only the day's report dir (``.gitignore`` filters it to ``.md`` +
    the small summary JSONs) and the lottery's refreshed source CSV.  Tracked
    aggregate trackers under ``Forecasted/{lottery}`` are picked up separately
    via ``git add -u`` on that path."""
    return [f"Forecasted/{lottery}/{date}", f"Data/{lottery}_data.csv"]


def publish_reports(lottery: str, date: str, push: bool = True) -> bool:
    """Commit (and optionally push) the day's human-readable reports to GitHub.

    Defensive by design — it must never abort the pipeline: a missing git, a
    non-repo, an empty diff, or a failed push are all logged and swallowed.
    Stages today's reports, refreshed data, the dedicated KL8 high-hit and
    fixed-ticket tracker files, and modifications to already tracked lottery
    reports. Code changes elsewhere are excluded. Skips cleanly when nothing
    changed and pushes the current branch non-interactively (credential helper
    handles auth).
    """
    import shutil

    git = shutil.which("git")
    if git is None:
        log("跳过自动发布: 未找到 git", "WARN")
        return False

    def _git(*a, timeout=180):
        return subprocess.run(
            [git, *a],
            cwd=str(PROJECT_ROOT),
            text=True,
            capture_output=True,
            timeout=timeout,
        )

    try:
        if _git("rev-parse", "--is-inside-work-tree").returncode != 0:
            log("跳过自动发布: 非 git 仓库", "WARN")
            return False
        _git("add", "--", *_publish_pathspecs(lottery, date))
        _git("add", "-u", "--", f"Forecasted/{lottery}")  # tracked trackers only
        if lottery == "kl8":
            new_trackers = [
                f"Forecasted/kl8/{name}"
                for name in (
                    "HIGH_HIT_40_45_TRACKER.md",
                    "high_hit_40_45_history.json",
                    "FIXED_TICKETS_TRACKER.md",
                    "fixed_tickets_history.json",
                )
                if (PROJECT_ROOT / "Forecasted" / "kl8" / name).is_file()
            ]
            # The fixed-ticket tracker also refreshes past dated pages, possibly
            # for a day the pipeline skipped; those files are new to Git.
            new_trackers += sorted(
                path.relative_to(PROJECT_ROOT).as_posix()
                for path in (PROJECT_ROOT / "Forecasted" / "kl8").glob(
                    "*/FIXED_TICKETS.md"
                )
            )
            if new_trackers:
                staged = _git("add", "--", *new_trackers)
                if staged.returncode != 0:
                    log(
                        f"自动发布: 跟踪文件暂存失败 — {staged.stderr.strip()[:200]}",
                        "ERROR",
                    )
                    return False
        if _git("diff", "--cached", "--quiet").returncode == 0:
            log("自动发布: 无报表变更, 跳过提交")
            return True
        msg = f"chore({lottery}): {date} 每日报表自动发布"
        commit = _git("commit", "-m", msg)
        if commit.returncode != 0:
            log(f"自动发布: 提交失败 — {commit.stderr.strip()[:200]}", "ERROR")
            return False
        log(f"自动发布: 已提交 ({msg})")
        if not push:
            return True
        pushed = _git("push", "origin", "HEAD")
        if pushed.returncode != 0:
            log(
                f"自动发布: 推送失败 (改动已本地提交) — {pushed.stderr.strip()[:200]}",
                "ERROR",
            )
            return False
        log("自动发布: 已推送到 GitHub ✅")
        return True
    except Exception as e:  # publishing must never crash the pipeline
        log(f"自动发布: 异常已忽略 — {e}", "ERROR")
        return False


def main():
    parser = argparse.ArgumentParser(description="多彩种每日一键运行")
    parser.add_argument(
        "--lottery",
        type=str,
        default="kl8",
        choices=["kl8", "dlt", "ssq", "all"],
        help="彩种 (默认: kl8)",
    )
    parser.add_argument("--skip-fetch", action="store_true", help="跳过数据抓取")
    parser.add_argument("--skip-train", action="store_true", help="跳过模型训练")
    parser.add_argument(
        "--force-train",
        action="store_true",
        help="即使 predictions.csv 已存在也强制重训 AG (改了模型/指标/时间轴后必须用)",
    )
    parser.add_argument("--report-only", action="store_true", help="只生成报告")
    parser.add_argument(
        "--skip-timesfm3",
        action="store_true",
        help="跳过 TimesFM 3.0 预测 (无 GPU / HuggingFace 不可达时使用)",
    )
    parser.add_argument(
        "--skip-timestral",
        action="store_true",
        help="跳过 Timestral-209M 预测 (E154 追踪流; 未安装 timestral 或权重时使用)",
    )
    parser.add_argument(
        "--date", type=str, default=None, help="指定目标日期 (YYYY-MM-DD)"
    )
    parser.add_argument(
        "--no-publish",
        action="store_true",
        help="跳过流水线后自动 commit+push kl8 报表到 GitHub (默认开启)",
    )
    parser.add_argument(
        "--fetch-attempts",
        type=int,
        default=3,
        help="抓取失败或数据未更新时的最多尝试次数 (默认: 3)",
    )
    parser.add_argument(
        "--fetch-delay",
        type=int,
        default=60,
        help="抓取重试间隔秒数 (默认: 60)",
    )
    args = parser.parse_args()
    if args.fetch_attempts < 1:
        parser.error("--fetch-attempts must be >= 1")
    if args.fetch_delay < 0:
        parser.error("--fetch-delay must be >= 0")

    if args.lottery == "all":
        targets = ["kl8", "dlt", "ssq"]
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
        name = LOTTERY_CONFIGS[lt]["name"]
        status = "成功" if ok else "失败"
        print(f"  {name}: {status}")
    print()

    # 自动发布: 流水线成功后, 把当天 kl8 人类可读报表 (.md + 小 json) commit+push 到
    # GitHub, 方便在线查看 (用户 2026-06-05). 仅 kl8; 重型产物已被 .gitignore 排除;
    # 失败不影响流水线退出码. 用 --no-publish 关闭。
    if not args.no_publish and results.get("kl8"):
        date = args.date or find_latest_pred_dir(LOTTERY_CONFIGS["kl8"]["pred_base"])
        if date:
            publish_reports("kl8", date, push=True)
        else:
            log("跳过自动发布: 找不到 kl8 最新预测目录", "WARN")

    # 退出码反映流水线结果, 让 cron 日志 / 监控能侦测到失败 (而非永远 exit 0)。
    if not all(results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
