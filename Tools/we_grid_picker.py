#!/usr/bin/env python3
"""
WE Grid Picker v2.1 — 从WE分位矩阵中选10/20个不同号码
=====================================================
v2.1 改进:
- 修复fallback顺序: 高分位优先 (q0.8→q0.7→q0.9→...) 而非index顺序
- 添加AVOID过滤: 排除引擎标记的负信号号码
- 添加矩阵标注/渲染功能 (get_annotated_matrix, render_matrix_markdown)
- 保留v2 COLUMN_PRIORITY (117天回测: Grid-10=31.5%, Grid-20=29.7%)

用法: python Tools/we_grid_picker.py [日期] [--top N]
"""
import pandas as pd
import numpy as np
import sys
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRED_DIR = PROJECT_ROOT / "Forecasted" / "kl8"
QUANTILES = ['0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9']

# 每列最优分位行 (基于117天历史命中率, 按命中率降序排列)
# 格式: (qi, ci, rate_pct)
COLUMN_PRIORITY = [
    (7,  5, 39),  # q0.8 × #6  — 39.3% (p=0.0005**)
    (5, 14, 34),  # q0.6 × #15 — 34.2% (p=0.017*)
    (4, 18, 34),  # q0.5 × #19 — 34.2% (p=0.017*)
    (6,  6, 33),  # q0.7 × #7  — 33.3% (p=0.027*)
    (3,  7, 33),  # q0.4 × #8  — 33.3% (p=0.027*)
    (1,  1, 32),  # q0.2 × #2  — 31.6%
    (1,  8, 32),  # q0.2 × #9  — 31.6%
    (6,  2, 32),  # q0.7 × #3  — 31.6%
    (7, 17, 31),  # q0.8 × #18 — 30.8%
    (4, 11, 31),  # q0.5 × #12 — 30.8%
    (2, 16, 30),  # q0.3 × #17 — 29.9%
    (5,  3, 30),  # q0.6 × #4  — 29.9%
    (8,  4, 29),  # q0.9 × #5  — 29.1%
    (3, 13, 30),  # q0.4 × #14 — 29.9%
    (3, 15, 29),  # q0.4 × #16 — 29.1%
    (3, 19, 30),  # q0.4 × #20 — 29.9%
    (3,  0, 28),  # q0.4 × #1  — 28.2%
    (6, 12, 29),  # q0.7 × #13 — 29.1%
    (1,  9, 27),  # q0.2 × #10 — 更新: q0.2×#9→q0.2×#10 (修正)
    (5, 10, 27),  # q0.6 × #11 — 27.4%
]

# v2.1: Fallback分位顺序 — 高分位优先 (基于WE_high evidence: p=0.034*)
FALLBACK_QI_ORDER = [7, 6, 8, 5, 4, 3, 2, 1, 0]  # q0.8→q0.7→q0.9→q0.6→...→q0.1

# v5.0.2: 单日全中最优固定格子 (117天穷举+WF验证)
# 选N个号码, 目标是单日全部命中
ALLHIT_CELLS = {
    3: [(0, 5), (5, 18), (3, 13)],     # q0.1×#6 + q0.6×#19 + q0.4×#14 → 7.7% (每13天)
    4: [(0, 5), (3, 5), (6, 5), (3, 19)],  # q0.1×#6 + q0.4×#6 + q0.7×#6 + q0.4×#20 → 4.3% (每23天)
    5: [(7, 5), (3, 7), (0, 5), (1, 7), (1, 8)],  # q0.8×#6+q0.4×#8+q0.1×#6+q0.2×#8+q0.2×#9 → 2.6% (每39天)
}


def _load_we_matrix(date_str):
    """加载WE分位矩阵, 返回 {quantile_str: [20 ints]}"""
    pf = PRED_DIR / date_str / "predictions.csv"
    if not pf.exists():
        return None

    preds = pd.read_csv(pf)
    we = preds[preds['model'].str.contains('WeightedEnsemble')]
    q_data = {}
    for _, r in we.iterrows():
        q = str(r['quantile'])
        if q == 'mean':
            continue
        q_data[q] = [int(round(max(1, min(80, r[f'number_{i}']))))
                     for i in range(1, 21)]

    if len(q_data) < 9:
        return None
    return q_data


def pick_numbers(date_str, n_pick=10, avoid=None):
    """
    从WE分位矩阵中选N个不同号码 (贪心去重)

    v2.1改进:
    - fallback使用高分位优先顺序 (q0.8→q0.7→q0.9→...)
    - 支持AVOID过滤 (排除引擎标记的负信号号码)
    """
    q_data = _load_we_matrix(date_str)
    if q_data is None:
        return None

    avoid_set = set(avoid) if avoid else set()
    selected = []
    used_nums = set()

    for qi_primary, ci, _ in COLUMN_PRIORITY:
        if len(selected) >= n_pick:
            break

        # 尝试该列的最优分位
        val = q_data[QUANTILES[qi_primary]][ci]
        if 1 <= val <= 80 and val not in used_nums and val not in avoid_set:
            selected.append({
                'cell': f'q{QUANTILES[qi_primary]}×#{ci+1}',
                'number': val,
                'qi': qi_primary,
                'ci': ci,
            })
            used_nums.add(val)
            continue

        # 最优分位重复或被AVOID, 按高分位优先顺序尝试其他分位
        found = False
        for qi_alt in FALLBACK_QI_ORDER:
            if qi_alt == qi_primary:
                continue
            val_alt = q_data[QUANTILES[qi_alt]][ci]
            if 1 <= val_alt <= 80 and val_alt not in used_nums and val_alt not in avoid_set:
                selected.append({
                    'cell': f'q{QUANTILES[qi_alt]}×#{ci+1}',
                    'number': val_alt,
                    'qi': qi_alt,
                    'ci': ci,
                })
                used_nums.add(val_alt)
                found = True
                break

        if not found:
            pass  # 该列所有分位号码都重复或AVOID, 跳过

    return selected


def pick_numbers_20(date_str, avoid=None):
    """选20个不同号码"""
    return pick_numbers(date_str, n_pick=20, avoid=avoid)


def pick_allhit(date_str, n_pick=3):
    """
    单日全中选号 — 从最优固定格子读取号码

    基于117天穷举优化的格子组合, 目标是最大化单日ALL-HIT概率:
      选3: 7.7% (每13天1次)  WF: 前8.6%/后6.8%
      选4: 4.3% (每23天1次)
      选5: 2.6% (每39天1次)
    """
    if n_pick not in ALLHIT_CELLS:
        return None

    q_data = _load_we_matrix(date_str)
    if q_data is None:
        return None

    cells = ALLHIT_CELLS[n_pick]
    selected = []
    used_nums = set()

    for qi, ci in cells:
        val = q_data[QUANTILES[qi]][ci]
        val = max(1, min(80, val))
        if val not in used_nums:
            selected.append({
                'cell': f'q{QUANTILES[qi]}×#{ci+1}',
                'number': val,
                'qi': qi,
                'ci': ci,
            })
            used_nums.add(val)

    return selected if len(selected) >= n_pick else None


def pick_numbers_coverage(date_str, n_pick=20, avoid=None, already_hit=None):
    """
    Coverage-aware picker: 排除已命中号码, 最大化覆盖速度

    v2.1最优策略: Grid-20 + 排除已命中 → 10/10平均2.2天 (vs 标准3.9天)
    """
    combined_avoid = set(avoid) if avoid else set()
    if already_hit:
        combined_avoid |= set(already_hit)
    return pick_numbers(date_str, n_pick=n_pick, avoid=list(combined_avoid))


def get_annotated_matrix(date_str, actual_nums=None, picked_nums=None):
    """
    返回带标注的9×20 WE分位矩阵

    返回:
        {
            'matrix': {q: [20 ints]},
            'picked_cells': set of (qi, ci),
            'hit_cells': set of (qi, ci),
            'picked_nums': set,
            'hit_nums': set,
        }
    """
    q_data = _load_we_matrix(date_str)
    if q_data is None:
        return None

    picked_set = set(picked_nums) if picked_nums else set()
    actual_set = set(actual_nums) if actual_nums else set()

    picked_cells = set()
    hit_cells = set()

    for qi, q in enumerate(QUANTILES):
        for ci, val in enumerate(q_data[q]):
            if val in picked_set:
                picked_cells.add((qi, ci))
            if val in actual_set:
                hit_cells.add((qi, ci))

    return {
        'matrix': q_data,
        'picked_cells': picked_cells,
        'hit_cells': hit_cells,
        'picked_nums': picked_set,
        'hit_nums': picked_set & actual_set if actual_set else set(),
    }


def render_matrix_markdown(date_str, actual_nums=None, picked_nums=None):
    """
    渲染带标注的9×20 WE分位矩阵为Markdown表格

    标记:
        [XX] = Grid Pick (被选中的格子)
        *XX* = 命中 (号码出现在实际开奖中)
        [*XX*] = 选中 + 命中
    """
    ann = get_annotated_matrix(date_str, actual_nums, picked_nums)
    if ann is None:
        return None

    q_data = ann['matrix']
    lines = []

    # Header
    cols = ' | '.join(f'#{i+1:>2}' for i in range(20))
    lines.append(f'| 分位 | {cols} |')
    lines.append(f'|------|' + '|'.join(['-----'] * 20) + '|')

    for qi, q in enumerate(QUANTILES):
        cells = []
        for ci, val in enumerate(q_data[q]):
            is_pick = (qi, ci) in ann['picked_cells']
            is_hit = (qi, ci) in ann['hit_cells']
            vs = f'{val:02d}'
            if is_pick and is_hit:
                cells.append(f'[**{vs}**]')
            elif is_pick:
                cells.append(f'[{vs}]')
            elif is_hit:
                cells.append(f'*{vs}*')
            else:
                cells.append(f' {vs} ')
        row = ' | '.join(cells)
        lines.append(f'| {q}  | {row} |')

    lines.append('')
    lines.append('图例: `[XX]`=Grid Pick, `*XX*`=命中, `[**XX**]`=Pick+命中')

    return '\n'.join(lines)


def render_matrix_image(date_str, actual_nums=None, picked_nums=None,
                        picked_10=None, engine_top20=None, avoid=None,
                        save_path=None, title_extra=None):
    """
    渲染9×20 WE分位矩阵为高对比度PNG图像

    颜色方案:
        - 白色底: 普通格子
        - 蓝色边框: Grid Pick (被选中)
        - 红色底: 命中 (号码在实际开奖中)
        - 金色底+蓝框: Pick + 命中
        - 浅绿底: Grid-10 pick (前10高置信)
        - 浅灰底: AVOID号码
        - 数字标在格子中央
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.font_manager import FontProperties
    # CJK font for Chinese text
    _cjk_font = FontProperties(family='Noto Sans CJK SC', size=10)
    _mono_font = FontProperties(family='monospace', size=10)

    ann = get_annotated_matrix(date_str, actual_nums, picked_nums)
    if ann is None:
        return None

    q_data = ann['matrix']
    picked_cells = ann['picked_cells']
    hit_cells = ann['hit_cells']
    picked_set = ann['picked_nums']
    actual_set = set(actual_nums) if actual_nums else set()
    pick10_set = set(picked_10) if picked_10 else set()
    top20_set = set(engine_top20) if engine_top20 else set()
    avoid_set = set(avoid) if avoid else set()

    nrows, ncols = 9, 20
    cell_w, cell_h = 1.8, 1.2
    fig_w = ncols * cell_w + 3.0
    fig_h = nrows * cell_h + 3.0

    fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h), dpi=120)
    ax.set_xlim(-0.5, ncols * cell_w + 0.5)
    ax.set_ylim(-0.5, nrows * cell_h + 1.0)
    ax.set_aspect('equal')
    ax.axis('off')

    # Colors — high contrast scheme
    C_BG = '#FAFAFA'
    C_HIT = '#E53935'          # 鲜红 - 命中
    C_PICK_HIT = '#FFB300'     # 琥珀金 - pick+命中
    C_PICK10 = '#C8E6C9'       # 绿色 - Grid-10 pick (更饱和)
    C_PICK20 = '#BBDEFB'       # 蓝色 - Grid-20 pick
    C_AVOID = '#EEEEEE'        # 浅灰 - AVOID
    C_BORDER_PICK = '#1565C0'  # 深蓝边框 - pick
    C_BORDER_PICK10 = '#2E7D32' # 深绿边框 - Grid-10 pick
    C_BORDER_HIT = '#B71C1C'   # 深红边框 - hit
    C_BORDER_BOTH = '#E65100'  # 深橙边框 - both
    C_TEXT = '#212121'
    C_TEXT_HIT = '#FFFFFF'
    C_GRID = '#BDBDBD'

    # Stats counters
    grid10_hits = 0
    grid20_hits = 0
    matrix_hits = 0

    for qi in range(nrows):
        q = QUANTILES[qi]
        for ci in range(ncols):
            val = q_data[q][ci]
            x = ci * cell_w
            y = (nrows - 1 - qi) * cell_h

            is_pick = (qi, ci) in picked_cells
            is_hit = (qi, ci) in hit_cells
            is_pick10 = val in pick10_set
            is_top20 = val in top20_set
            is_avoid = val in avoid_set

            if is_hit:
                matrix_hits += 1

            # Determine cell color
            if is_pick and is_hit:
                fc = C_PICK_HIT
                ec = C_BORDER_BOTH
                lw = 3.5
                tc = C_TEXT
                if is_pick10:
                    grid10_hits += 1
                grid20_hits += 1
            elif is_pick:
                fc = C_PICK10 if is_pick10 else C_PICK20
                ec = C_BORDER_PICK10 if is_pick10 else C_BORDER_PICK
                lw = 2.5
                tc = C_TEXT
            elif is_hit:
                fc = C_HIT
                ec = C_BORDER_HIT
                lw = 2.0
                tc = C_TEXT_HIT
            elif is_avoid:
                fc = C_AVOID
                ec = C_GRID
                lw = 0.5
                tc = '#9E9E9E'
            else:
                fc = C_BG
                ec = C_GRID
                lw = 0.5
                tc = '#616161'

            rect = mpatches.FancyBboxPatch(
                (x + 0.05, y + 0.05), cell_w - 0.1, cell_h - 0.1,
                boxstyle="round,pad=0.05",
                facecolor=fc, edgecolor=ec, linewidth=lw
            )
            ax.add_patch(rect)

            # Number text
            fontsize = 12 if (is_pick or is_hit) else 10
            fontweight = 'bold' if (is_pick or is_hit) else 'normal'
            ax.text(x + cell_w / 2, y + cell_h / 2, str(val),
                    ha='center', va='center', fontsize=fontsize,
                    fontweight=fontweight, color=tc,
                    fontfamily='monospace')

    # Row labels (quantiles)
    for qi, q in enumerate(QUANTILES):
        y = (nrows - 1 - qi) * cell_h
        ax.text(-0.4, y + cell_h / 2, f'q{q}',
                ha='right', va='center', fontsize=9,
                fontweight='bold', fontfamily='monospace', color='#424242')

    # Column labels
    for ci in range(ncols):
        x = ci * cell_w
        ax.text(x + cell_w / 2, nrows * cell_h + 0.3, f'#{ci+1}',
                ha='center', va='bottom', fontsize=8,
                fontweight='bold', fontfamily='monospace', color='#616161')

    # Title
    title_parts = [f'{date_str}  WE Quantile Matrix']
    if actual_set:
        if pick10_set:
            title_parts.append(f'Grid-10: {grid10_hits}/{len(pick10_set)}')
        if picked_set:
            title_parts.append(f'Grid-20: {grid20_hits}/{len(picked_set)}')
        title_parts.append(f'Matrix hits: {matrix_hits}/180')
    if title_extra:
        title_parts.append(title_extra)

    ax.text(ncols * cell_w / 2, nrows * cell_h + 0.9,
            '  |  '.join(title_parts),
            ha='center', va='bottom', fontsize=12,
            fontweight='bold', color='#212121')

    # Legend
    legend_items = [
        (C_PICK10, C_BORDER_PICK10, 'Grid-10 Pick'),
        (C_PICK20, C_BORDER_PICK, 'Grid-20 Pick'),
        (C_HIT, C_BORDER_HIT, 'Hit (actual)'),
        (C_PICK_HIT, C_BORDER_BOTH, 'Pick + Hit'),
    ]
    if avoid_set:
        legend_items.append((C_AVOID, C_GRID, 'AVOID'))

    legend_y = -0.4
    legend_x_start = 0.5
    for i, (fc, ec, label) in enumerate(legend_items):
        lx = legend_x_start + i * (ncols * cell_w / len(legend_items))
        rect = mpatches.FancyBboxPatch(
            (lx, legend_y), 0.6, 0.4,
            boxstyle="round,pad=0.03",
            facecolor=fc, edgecolor=ec, linewidth=1.5
        )
        ax.add_patch(rect)
        ax.text(lx + 0.8, legend_y + 0.2, label,
                ha='left', va='center', fontsize=7.5, color='#424242')

    plt.tight_layout(pad=0.5)

    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        plt.close(fig)
        return str(save_path)
    else:
        plt.close(fig)
        return fig


def main():
    n_pick = 10
    date_str = None

    args = sys.argv[1:]
    for arg in args:
        if arg.startswith('--top'):
            continue
        elif arg.isdigit() and int(arg) <= 20:
            n_pick = int(arg)
        elif arg.startswith('2'):
            date_str = arg

    if '--top' in sys.argv:
        idx = sys.argv.index('--top')
        if idx + 1 < len(sys.argv):
            n_pick = int(sys.argv[idx + 1])

    if date_str is None:
        dates = sorted(d.name for d in PRED_DIR.iterdir()
                      if d.is_dir() and (d / 'predictions.csv').exists())
        date_str = dates[-1] if dates else None

    if not date_str:
        print("No predictions found")
        return

    print(f"WE Grid Picker v2.1 — {date_str} (Top-{n_pick})")
    print("=" * 50)

    # 尝试从daily_report.json读取AVOID
    report_path = PRED_DIR / date_str / "daily_report.json"
    avoid = None
    if report_path.exists():
        with open(report_path) as f:
            rdata = json.load(f)
        avoid = rdata.get('avoid')

    picks = pick_numbers(date_str, n_pick, avoid=avoid)
    if not picks:
        return

    print(f"\n{'#':>3} {'Cell':>14} {'Number':>8}")
    print("-" * 30)
    for i, p in enumerate(picks, 1):
        print(f"  {i:>2} {p['cell']:>14} → {p['number']:>4}")

    nums = sorted(p['number'] for p in picks)
    print(f"\nGrid-{n_pick} 选号: {nums}")
    print(f"共 {len(set(nums))} 个不同号码")


if __name__ == '__main__':
    main()
