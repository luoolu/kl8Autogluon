#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KL8 WE预测表格动画
===================

WE table布局: 纵轴=分位数(0.1~0.9), 横轴=20个号码位置, 命中高亮

用法:
  python Tools/generate_grid_animation.py                    # 全部日期
  python Tools/generate_grid_animation.py --days 30          # 最近30天
  python Tools/generate_grid_animation.py --fps 3            # 3帧/秒
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.font_manager as fm
import matplotlib.animation as animation
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import load_data, get_actual

PRED_BASE = PROJECT_ROOT / "Forecasted" / "kl8"

# CJK font
_CJK_FONT_PROP = None
for _fp in [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
]:
    if Path(_fp).exists():
        _CJK_FONT_PROP = fm.FontProperties(fname=_fp)
        break
plt.rcParams["axes.unicode_minus"] = False

QUANTILE_ORDER = ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"]
NUM_COLS = [f"number_{i}" for i in range(1, 21)]
N_ROWS = len(QUANTILE_ORDER)  # 9
N_COLS = 20

THEME = {
    "bg": "#0f1923",
    "cell_hit": "#e94560",
    "cell_miss": "#1a2a3a",
    "cell_border": "#253545",
    "text_hit": "#ffffff",
    "text_miss": "#556677",
    "text_light": "#d4dde8",
    "text_dim": "#4a6070",
    "accent": "#e94560",
    "accent_soft": "#ff6b81",
}


def _text(ax, x, y, s, **kwargs):
    """ax.text with CJK font support."""
    if _CJK_FONT_PROP is not None and any("\u4e00" <= ch <= "\u9fff" for ch in str(s)):
        fp = _CJK_FONT_PROP.copy()
        if "fontsize" in kwargs:
            fp.set_size(kwargs.pop("fontsize"))
        if "fontweight" in kwargs:
            fp.set_weight(kwargs.pop("fontweight"))
        return ax.text(x, y, s, fontproperties=fp, **kwargs)
    return ax.text(x, y, s, **kwargs)


def load_we_table(date_str: str) -> pd.DataFrame | None:
    """Load WE predictions as 9×20 table (q0.1~0.9 × position)."""
    pred_file = PRED_BASE / date_str / "predictions.csv"
    if not pred_file.exists():
        return None

    df = pd.read_csv(pred_file)
    we = df[df["model"] == "WeightedEnsemble"].copy()
    if we.empty:
        return None

    we["quantile"] = we["quantile"].astype(str)
    we = we.set_index("quantile")[NUM_COLS]

    rows = [q for q in QUANTILE_ORDER if q in we.index]
    if not rows:
        return None
    return we.loc[rows]


def get_available_dates(days: int | None = None) -> list[str]:
    """Get sorted dates with both predictions and actuals."""
    df, _ = load_data()
    actual_dates = set(df["date"].dt.strftime("%Y-%m-%d"))

    pred_dates = []
    for d in sorted(PRED_BASE.iterdir()):
        if d.is_dir() and d.name.startswith("2") and (d / "predictions.csv").exists():
            if d.name in actual_dates:
                pred_dates.append(d.name)

    if days:
        pred_dates = pred_dates[-days:]
    return pred_dates


def draw_frame(
    ax: plt.Axes,
    date_str: str,
    we_table: pd.DataFrame,
    actual: set[int],
    rolling_hits: list[int],
    rolling_total: list[int],
) -> None:
    """Draw one frame of the WE table animation."""
    ax.clear()

    n_rows = len(we_table)
    x_off = 1.5
    y_off = 1.2

    ax.set_xlim(-0.2, x_off + N_COLS + 1.0)
    ax.set_ylim(y_off + n_rows + 0.8, -1.6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_facecolor(THEME["bg"])

    # Count hits
    hits_count = 0
    total_cells = 0
    for q in we_table.index:
        for col in NUM_COLS:
            val = int(round(max(1, min(80, we_table.loc[q, col]))))
            total_cells += 1
            if val in actual:
                hits_count += 1

    hit_pct = hits_count / total_cells * 100 if total_cells else 0

    # Title
    _text(ax, x_off + N_COLS * 0.5, -1.2,
          date_str, ha="center", va="center",
          fontsize=16, fontweight="bold", color=THEME["text_light"])

    hit_color = THEME["accent"] if hit_pct > 25 else THEME["text_dim"]
    arrow = "▲" if hit_pct > 25 else "▼" if hit_pct < 25 else "─"
    _text(ax, x_off + N_COLS * 0.5, -0.5,
          f"命中: {hits_count}/{total_cells} ({hit_pct:.0f}%) {arrow}",
          ha="center", va="center", fontsize=9, color=hit_color)

    # Column headers
    for ci in range(N_COLS):
        x = x_off + ci + 0.5
        _text(ax, x, y_off - 0.3, f"P{ci+1}", ha="center", va="center",
              fontsize=6, color=THEME["text_dim"])

    # Rows
    for ri, q in enumerate(we_table.index):
        y = y_off + ri + 0.5

        # Quantile label
        label_color = THEME["accent_soft"] if q in ("0.5", "0.6") else THEME["text_dim"]
        _text(ax, x_off - 0.2, y, f"q{q}", ha="right", va="center",
              fontsize=8, fontweight="bold", color=label_color)

        row_hits = 0
        for ci, col in enumerate(NUM_COLS):
            x = x_off + ci + 0.5
            val = int(round(max(1, min(80, we_table.loc[q, col]))))
            is_hit = val in actual

            if is_hit:
                row_hits += 1
                bg = THEME["cell_hit"]
                tc = THEME["text_hit"]
                alpha = 0.95
                fs, fw = 9, "bold"
            else:
                bg = THEME["cell_miss"]
                tc = THEME["text_miss"]
                alpha = 0.6
                fs, fw = 7.5, "normal"

            rect = mpatches.FancyBboxPatch(
                (x - 0.46, y - 0.43), 0.92, 0.86,
                boxstyle="round,pad=0.04",
                facecolor=bg, edgecolor=THEME["cell_border"],
                alpha=alpha, linewidth=0.3,
            )
            ax.add_patch(rect)
            _text(ax, x, y, str(val), ha="center", va="center",
                  fontsize=fs, fontweight=fw, color=tc)

        # Row hit count
        rh_color = THEME["accent"] if row_hits >= 7 else (
            THEME["text_light"] if row_hits >= 5 else THEME["text_dim"]
        )
        _text(ax, x_off + N_COLS + 0.15, y,
              str(row_hits), ha="left", va="center",
              fontsize=8, fontweight="bold", color=rh_color)

    # Rolling stats
    if rolling_hits:
        n_recent = min(30, len(rolling_hits))
        recent_h = sum(rolling_hits[-n_recent:])
        recent_t = sum(rolling_total[-n_recent:])
        avg = recent_h / recent_t * 100 if recent_t else 25
        _text(ax, x_off + N_COLS * 0.5, y_off + n_rows + 0.3,
              f"近{n_recent}天均值: {avg:.1f}%  |  基线: 25%",
              ha="center", va="center", fontsize=8, color=THEME["text_dim"])


def generate_animation(
    days: int | None = None,
    fps: int = 2,
    output_name: str = "grid_hits_only_animation.gif",
) -> Path:
    """Generate the WE table animated GIF."""
    print(f"天数: {days or 'all'}, fps: {fps}")

    dates = get_available_dates(days)
    if not dates:
        print("没有可用数据")
        sys.exit(1)

    print(f"日期范围: {dates[0]} ~ {dates[-1]} ({len(dates)}天)")

    df, target_cols = load_data()

    frames_data = []
    rolling_hits: list[int] = []
    rolling_total: list[int] = []

    for date_str in dates:
        actual = get_actual(df, target_cols, date_str)
        if actual is None:
            continue
        we_table = load_we_table(date_str)
        if we_table is None:
            continue

        h, t = 0, 0
        for q in we_table.index:
            for col in NUM_COLS:
                val = int(round(max(1, min(80, we_table.loc[q, col]))))
                t += 1
                if val in actual:
                    h += 1
        rolling_hits.append(h)
        rolling_total.append(t)

        frames_data.append({
            "date": date_str,
            "we_table": we_table,
            "actual": actual,
            "rolling_hits": list(rolling_hits),
            "rolling_total": list(rolling_total),
        })

    print(f"有效帧: {len(frames_data)}")

    fig, ax = plt.subplots(figsize=(14, 7.5), facecolor=THEME["bg"])
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.03)

    def animate(i: int) -> list:
        fd = frames_data[i]
        draw_frame(
            ax, fd["date"], fd["we_table"], fd["actual"],
            fd["rolling_hits"], fd["rolling_total"],
        )
        return []

    anim = animation.FuncAnimation(
        fig, animate, frames=len(frames_data),
        interval=1000 // fps, blit=False,
    )

    out_path = PRED_BASE / output_name
    print(f"生成GIF: {out_path} ...")
    anim.save(str(out_path), writer="pillow", fps=fps, dpi=100)
    plt.close(fig)

    file_size = out_path.stat().st_size / 1024 / 1024
    print(f"完成: {out_path} ({file_size:.1f}MB, {len(frames_data)}帧)")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="KL8 WE表格动画生成器")
    parser.add_argument("--days", type=int, default=None, help="最近N天")
    parser.add_argument("--fps", type=int, default=2, help="帧率 (默认: 2)")
    parser.add_argument("--output", type=str, default="grid_hits_only_animation.gif")
    args = parser.parse_args()
    generate_animation(days=args.days, fps=args.fps, output_name=args.output)


if __name__ == "__main__":
    main()
